"""Uji skenario Tabel 6.2 dan NFR.  Jalankan: python -m unittest -v tests/test_agen.py"""
import sys, tempfile, time, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent
import app as web

TMP = Path(tempfile.mkdtemp())
BASE = dict(brand="lokal", age="25", height="170", weight="65", fit="standar", gender="Laki-laki")


def make(model=None):
    return agent.SizeAgent(model=model, logger=agent.Logger(TMP / "events.jsonl"), feedback_path=TMP / "feedback.csv")


class Situasi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = make()

    def req(self, **kw):
        return self.a.act({**BASE, **kw})

    def test_01_isian_kosong(self):
        self.assertEqual(self.req(weight="")["errors"], ["Berat belum diisi."])

    def test_02_nilai_tidak_wajar(self):
        self.assertIn("errors", self.req(height="20"))
        self.assertIn("errors", self.req(age="200"))

    def test_03_di_luar_rentang_latih(self):
        r = self.req(weight="150")
        self.assertEqual(r["confidence_level"], "Rendah")
        self.assertTrue(any("di luar rentang" in m for m in r["message"]))

    def test_04_gender_hanya_konteks(self):
        self.assertEqual(self.req(gender="Laki-laki"), self.req(gender="Perempuan"))

    def test_05_dua_ukuran_berimbang_urutan_benar(self):
        ev = agent.ConfidenceEvaluator()
        probs = dict.fromkeys(agent.ORDER, 0.0) | {"XXL": 0.45, "XL": 0.40}
        _, notes = ev.evaluate(probs, "XXL", "XL", dict(weight=70, age=25, height=170), {})
        self.assertTrue(any("pilih XL untuk gaya Slim/Regular atau XXL" in n for n in notes))

    def test_06_xxl_keyakinan_diturunkan(self):
        ev = agent.ConfidenceEvaluator()
        probs = dict.fromkeys(agent.ORDER, 0.0) | {"XXL": 0.7, "XL": 0.2}
        level, notes = ev.evaluate(probs, "XXL", "XL", dict(weight=70, age=25, height=170), {})
        self.assertEqual(level, "Sedang")
        self.assertTrue(any("XXL" in n for n in notes))

    def test_07_keyakinan_rendah(self):
        r = self.req(height="165", weight="60")
        if r["confidence_level"] == "Rendah":
            self.assertTrue(any("size chart" in m for m in r["message"]))

    def test_08_model_gagal_dimuat(self):
        r = make(agent.SizeModel(TMP / "tidak_ada.pkl")).act(BASE)
        self.assertIn("Mode Cadangan", r["message"][0])

    def test_09_timeout_inferensi(self):
        a = make()
        a.TIMEOUT = 0.05
        a.decide = lambda data: time.sleep(0.3)
        self.assertIn("Mode Cadangan", a.act(BASE)["message"][0])

    def test_10_format_salah(self):
        self.assertEqual(self.req(height="abc")["errors"], ["Tinggi: isi dengan angka."])

    def test_11_pertanyaan_di_luar_ukuran(self):
        self.assertFalse(self.a.answer("siapa presiden sekarang?")["dalam_lingkup"])
        self.assertTrue(self.a.answer("ukuran saya apa?")["dalam_lingkup"])

    def test_12_umpan_balik_tersimpan(self):
        self.assertEqual(self.a.learn({**BASE, "size": "L"}), {"ok": True})
        self.assertIn("lokal,65.0,25.0,170.0,L", (TMP / "feedback.csv").read_text())

    def test_13_log_tanpa_identitas(self):
        self.req()
        last = (TMP / "events.jsonl").read_text().strip().splitlines()[-1]
        for kata in ("gender", "Laki", "ip", "nama"):
            self.assertNotIn(f'"{kata}', last)

    def test_15_luar_punya_peluang(self):
        for w in (50, 65, 80, 95):
            r = self.req(weight=w, brand="luar")
            self.assertAlmostEqual(sum(r["probabilities"].values()), 1.0, places=6)

    def test_14_rekomendasi_adalah_peluang_tertinggi(self):
        for brand in ("lokal", "luar"):
            for fit in ("slim", "standar", "longgar"):
                for h in range(150, 196, 5):
                    for w in range(40, 131, 5):
                        r = self.req(height=h, weight=w, brand=brand, fit=fit)
                        self.assertEqual(r["probabilities"][r["primary_size"]], max(r["probabilities"].values()))


class TigaPreferensi(unittest.TestCase):
    def test_slim_turun_longgar_naik(self):
        a, i = make(), agent.ORDER.index
        for brand in ("lokal", "luar"):
            for h in range(150, 196, 5):
                for w in range(40, 131, 5):
                    r = {f: a.act({**BASE, "brand": brand, "height": h, "weight": w, "fit": f}) for f in ("slim", "standar", "longgar")}
                    n = i(r["standar"]["primary_size"])
                    self.assertEqual(i(r["slim"]["primary_size"]), max(n - 1, 0))
                    self.assertEqual(i(r["longgar"]["primary_size"]), min(n + 1, 6))


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        web.agent = make()
        cls.c = web.app.test_client()

    def test_recommend(self):
        self.assertEqual(self.c.post("/recommend", json=BASE).status_code, 200)

    def test_input_bukan_json_tidak_membuat_server_berhenti(self):
        for payload in ("bukan json", "[1,2]", "null"):
            self.assertEqual(self.c.post("/recommend", data=payload, content_type="application/json").status_code, 400)

    def test_ask_dan_health(self):
        self.assertIn("jawaban", self.c.post("/ask", json={"question": "cuaca hari ini"}).get_json())
        self.assertEqual(self.c.get("/health").get_json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
