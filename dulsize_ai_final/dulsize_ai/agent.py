"""Agen DULSIZE AI (utility based learning agent): Perceive -> Validate -> Infer -> Decide -> Act.

Modul mengikuti Gambar 4.1 / Tabel 4.2: Input Validator, Preprocessor, Size Predictor, Confidence Evaluator,
Recommendation Composer, Fallback Rule-based, Logger anonim, dan SizeAgent sebagai Agent Controller."""
import csv, json, math, os, pickle, re, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent
ORDER = ["XXS", "S", "M", "L", "XL", "XXL", "XXXL"]
LEVELS = ["Rendah", "Sedang", "Tinggi"]
RULES = {"height": ("Tinggi", 100, 230), "weight": ("Berat", 25, 300), "age": ("Usia", 10, 100)}


def nama(size):
    return "3XL" if size == "XXXL" else size


class UserInput:
    """Input Validator."""

    def __init__(self, request):
        self.raw = request if isinstance(request, dict) else {}

    def validate(self):
        data, errors = {}, []
        for key, (label, lo, hi) in RULES.items():
            text = str(self.raw.get(key) if self.raw.get(key) is not None else "").strip().replace(",", ".")
            if not text:
                errors.append(f"{label} belum diisi.")
                continue
            try:
                value = float(text)
                if not math.isfinite(value):
                    raise ValueError
            except ValueError:
                errors.append(f"{label}: isi dengan angka.")
                continue
            if not lo <= value <= hi:
                errors.append(f"{label} harus {lo}–{hi}.")
            data[key] = value
        for key, label, allowed in (("gender", "Jenis kelamin", ("Laki-laki", "Perempuan")),
                                    ("fit", "Preferensi pemasangan", ("slim", "standar", "longgar")),
                                    ("brand", "Jenis brand", ("lokal", "luar"))):
            if self.raw.get(key) not in allowed:
                errors.append(f"{label} belum dipilih.")
            data[key] = self.raw.get(key)
        return data, errors


class Preprocessor:
    """Susun vektor fitur dan normalisasi dengan StandardScaler milik model."""

    @staticmethod
    def transform(bundle, data):
        return bundle["scaler"].transform([[data[f] for f in bundle["features"]]])


class SizeModel:
    """Size Predictor: Random Forest teroptimasi GA, satu model per dataset (lokal dan brand luar)."""
    algorithm = "Random Forest + Algoritma Genetik"

    def __init__(self, path=ROOT / "model.pkl", autoload=True):
        self.path, self.bundles, self.mtime = Path(path), {}, None
        self.lock = threading.Lock()
        if autoload:
            self.load()

    @property
    def version(self):
        return {brand: b["version"] for brand, b in self.bundles.items()}

    @property
    def classes(self):
        return {brand: [str(c) for c in b["model"].classes_] for brand, b in self.bundles.items()}

    def train(self, brand, frame, params, features, seed=42):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        scaler = StandardScaler().fit(frame[features].values)
        model = RandomForestClassifier(random_state=seed, **params)
        model.fit(scaler.transform(frame[features].values), frame["size"])
        model.n_jobs = 1
        self.bundles[brand] = {
            "model": model, "scaler": scaler, "encoder": LabelEncoder().fit(frame["size"]), "features": list(features),
            "range": {f: (float(frame[f].min()), float(frame[f].max())) for f in ("weight", "age", "height")},
            "counts": frame["size"].value_counts().to_dict(), "version": time.strftime("%Y%m%d-%H%M")}
        return self.bundles[brand]

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self.bundles, f)
        os.replace(tmp, self.path)                  # ganti atomik: server tidak pernah membaca file setengah jadi

    def load(self):
        try:
            mtime = self.path.stat().st_mtime
            with open(self.path, "rb") as f:
                self.bundles, self.mtime = pickle.load(f), mtime
        except Exception as e:                      # agen tetap jalan dengan mode cadangan
            print("Model gagal dimuat:", e)

    def reload_if_changed(self):
        """Model hasil latih ulang dipakai tanpa mematikan layanan."""
        with self.lock:
            if self.path.exists() and self.path.stat().st_mtime != self.mtime:
                self.load()

    def predict_proba(self, brand, data):
        b = self.bundles[brand]
        probs = dict(zip(b["model"].classes_, b["model"].predict_proba(Preprocessor.transform(b, data))[0]))
        return {s: float(probs.get(s, 0.0)) for s in ORDER}

    def info(self, brand):
        return self.bundles[brand]


class ConfidenceEvaluator:
    threshold = {"tinggi": 0.60, "sedang": 0.40, "berimbang": 0.10}

    def level(self, conf, size, data, ranges, counts=None):
        """Tinggi/Sedang/Rendah dari peluang ukuran; XXL turun satu tingkat, di luar rentang latih selalu Rendah."""
        level = 2 if conf >= self.threshold["tinggi"] else 1 if conf >= self.threshold["sedang"] else 0
        level -= size == "XXL" and (counts or {}).get("XXL", 0) < 100
        if any(not lo <= data[f] <= hi for f, (lo, hi) in ranges.items()):
            level = 0
        return max(level, 0)

    def evaluate(self, probs, first, second, data, ranges, counts=None):
        conf, notes = probs[first], []
        level = self.level(conf, first, data, ranges, counts)
        if first == "XXL" and (counts or {}).get("XXL", 0) < 100:
            notes.append("Data latih XXL sangat sedikit, cek tabel ukuran produk.")
        if any(not lo <= data[f] <= hi for f, (lo, hi) in ranges.items()):
            notes.append("Data di luar rentang latih, bandingkan dengan tabel ukuran manual.")
        if conf - probs[second] < self.threshold["berimbang"]:
            small, big = sorted((first, second), key=ORDER.index)
            notes.append(f"{nama(first)} dan {nama(second)} sama-sama layak: pilih {nama(small)} untuk gaya Slim/Regular "
                         f"atau {nama(big)} untuk gaya Oversized.")
        if level == 0:
            notes.append("Keyakinan rendah, bandingkan dengan size chart.")
        return LEVELS[level], notes


@dataclass
class Recommendation:
    primary_size: str
    alternative_size: str
    standard_size: str
    confidence_level: str
    probabilities: dict = field(default_factory=dict)
    message: list = field(default_factory=list)

    def to_response(self):
        return self.__dict__.copy()


class RecommendationComposer:
    """Preferensi pemasangan menggeser seluruh peluang satu ukuran: slim (Fitted Tee) ke bawah, longgar (Oversize Reguler) ke atas.
    Karena itu ukuran yang direkomendasikan selalu yang persentasenya tertinggi."""
    STEP = {"slim": -1, "standar": 0, "longgar": 1}

    def shift(self, probs, fit):
        standard = max(probs, key=probs.get)
        step = self.STEP[fit]
        if not step:
            return probs, standard, []
        i = ORDER.index(standard)
        if not 0 <= i + step < len(ORDER):
            return probs, standard, [f"{nama(standard)} sudah ukuran {'terkecil' if step < 0 else 'terbesar'}, tidak bisa digeser."]
        moved = {s: probs[ORDER[k - step]] if 0 <= k - step < len(ORDER) else 0.0 for k, s in enumerate(ORDER)}
        total = sum(moved.values())
        moved = {s: p / total for s, p in moved.items()}
        arah = "lebih kecil" if step < 0 else "lebih besar"
        return moved, standard, [f"Preferensi {fit}: digeser satu ukuran {arah} dari ukuran standar Anda ({nama(standard)})."]


# Di Vercel hanya /tmp yang bisa ditulis (isinya sementara).
WRITABLE = Path("/tmp") if os.environ.get("VERCEL") else ROOT


class FallbackRule:
    """Tabel 5.4: perkiraan dari Indeks Massa Tubuh bila model gagal atau timeout."""
    TABLE = ((18.5, "S", "XXS"), (23.0, "M", "S"), (27.5, "L", "M"), (32.5, "XL", "L"), (math.inf, "XXL", "XXXL"))

    def recommend(self, data, gap=0):
        bmi = data["weight"] / (data["height"] / 100) ** 2
        main, alt = next((m, a) for limit, m, a in self.TABLE if bmi < limit)
        main, alt = (ORDER[max(ORDER.index(s) - gap, 0)] for s in (main, alt))
        return Recommendation(main, alt, main, "Rendah", {}, ["Mode Cadangan (Model Offline): perkiraan dari Indeks Massa Tubuh."])


class Logger:
    """Catatan anonim: tanpa nama, alamat IP, jenis kelamin, atau pengenal pengguna."""

    def __init__(self, path=WRITABLE / "logs" / "events.jsonl"):
        self.path, self.lock = Path(path), threading.Lock()

    def record(self, status, **extra):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event = {"event_id": uuid.uuid4().hex, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status, **extra}
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")


class SizeAgent:
    """Agent Controller."""
    TIMEOUT = 1.5                                   # detik; lewat dari ini pindah ke mode cadangan
    TOPIC = re.compile(r"ukuran|size|baju|pakaian|kaos|kemeja|jaket|tinggi|berat|badan|umur|usia|slim|longgar|"
                       r"regular|oversize|\b(xxs|xs|xl|xxl|xxxl|3xl)\b", re.I)

    def __init__(self, model=None, logger=None, feedback_path=WRITABLE / "data" / "feedback.csv"):
        self.model = model or SizeModel()
        self.logger = logger or Logger()
        self.validator = UserInput
        self.evaluator, self.composer, self.fallback_rule = ConfidenceEvaluator(), RecommendationComposer(), FallbackRule()
        self.threshold = self.evaluator.threshold
        self.brands = json.loads((ROOT / "brands.json").read_text(encoding="utf-8"))
        self.pool, self.feedback_path, self.feedback_lock = ThreadPoolExecutor(8), Path(feedback_path), threading.Lock()

    # ---------- Perceive ----------
    def perceive(self, request):
        return self.validator(request).validate()

    # ---------- Decide ----------
    def alternative(self, brand, primary):
        """Alternatif mengikuti arah potongan brand (brands.json): brand luar potongannya besar, jadi alternatifnya
        satu ukuran lebih KECIL; brand lokal potongannya kecil, jadi alternatifnya satu ukuran lebih BESAR.
        Di ujung deret (XXS atau XXXL) hanya satu arah yang ada, maka dipakai arah sebaliknya."""
        step = 1 if self.brands[brand].get("arah_alternatif", "naik") == "naik" else -1
        i = ORDER.index(primary)
        return ORDER[i + step] if 0 <= i + step < len(ORDER) else ORDER[i - step]

    def _utility(self, data, brand):
        """Urutkan probabilitas semua ukuran, nilai keyakinan, lalu susun rekomendasi."""
        probs, standard, fit_notes = self.composer.shift(self.model.predict_proba(brand, data), data["fit"])
        first = sorted(probs, key=probs.get, reverse=True)[0]
        second = self.alternative(brand, first)
        info = self.model.info(brand)
        level, notes = self.evaluator.evaluate(probs, first, second, data, info["range"], info["counts"])
        if data["fit"] != "standar":               # saran gaya sudah diterapkan lewat pergeseran
            notes = [n.split(": pilih ")[0] + "." if ": pilih " in n else n for n in notes]
        arah = self.brands[brand].get("arah_alternatif", "naik")
        alt_note = (f"Alternatif dibuat satu ukuran lebih {'besar' if ORDER.index(second) > ORDER.index(first) else 'kecil'}: "
                    + ("potongan brand luar umumnya lebih besar dari ukuran lokal." if arah == "turun"
                       else "cadangan bila potongan lokal terasa sempit."))
        if probs[second] < 0.05:
            alt_note += f" Peluang {nama(second)} di data hanya {round(probs[second] * 100)}%, jadi pakai sebagai cadangan."
        return Recommendation(first, second, standard, level, probs, notes + fit_notes + [alt_note])

    def decide(self, data):
        rec = self._utility(data, data["brand"])
        gap = self.brands[data["brand"]]["minimal_di_bawah_lokal"]
        if not gap:
            return rec
        # Multi-brand: potongan brand luar lebih besar, jadi ukurannya di bawah ukuran lokal.
        local = self._utility(data, "lokal")
        cap = lambda s: max(ORDER.index(s) - gap, 0)
        p, st = cap(local.primary_size), cap(local.standard_size)
        if ORDER.index(rec.primary_size) <= p and ORDER.index(rec.standard_size) <= st:
            return rec
        primary = ORDER[min(ORDER.index(rec.primary_size), p)]
        standard = ORDER[min(ORDER.index(rec.standard_size), st)]
        i = ORDER.index(primary)
        alternative = self.alternative(data["brand"], primary)
        note = f"Potongan brand luar lebih besar, jadi ukurannya disesuaikan di bawah ukuran lokal Anda ({nama(local.primary_size)})."
        # Peluang yang ditampilkan tetap angka asli model brand luar untuk ukuran tersebut.
        info = self.model.info("luar")
        level = LEVELS[self.evaluator.level(rec.probabilities[primary], primary, data, info["range"], info["counts"])]
        return Recommendation(primary, alternative, standard, level, rec.probabilities, [note])

    def fallback(self, data):
        rec = self.fallback_rule.recommend(data, self.brands[data["brand"]]["minimal_di_bawah_lokal"])
        rec.alternative_size = self.alternative(data["brand"], rec.primary_size)
        return rec

    # ---------- Act ----------
    def act(self, request):
        start = time.perf_counter()
        data, errors = self.perceive(request)
        if errors:
            self.logger.record("input_tidak_valid")
            return {"errors": errors}
        status = "ok"
        try:
            self.model.reload_if_changed()
            rec = self.pool.submit(self.decide, data).result(timeout=self.TIMEOUT)
        except Exception as e:                      # model gagal dimuat, error inferensi, atau timeout
            rec, status = self.fallback(data), "fallback_" + type(e).__name__
        self.logger.record(status, latency_ms=round((time.perf_counter() - start) * 1000, 1), brand=data["brand"],
                           x={f: data[f] for f in ("weight", "age", "height")},
                           size=rec.primary_size, level=rec.confidence_level)
        return rec.to_response()

    # ---------- Learn ----------
    def learn(self, request):
        """Simpan data anonim yang disetujui pengguna untuk pelatihan ulang."""
        data, errors = self.perceive(request)
        size = request.get("size") if isinstance(request, dict) else None
        if errors or size not in ORDER:
            return {"errors": errors or ["Ukuran tidak dikenal."]}
        with self.feedback_lock:
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.feedback_path.exists()
            with open(self.feedback_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["brand", "weight", "age", "height", "size"])
                w.writerow([data["brand"], data["weight"], data["age"], data["height"], size])
        self.logger.record("umpan_balik")
        return {"ok": True}

    # ---------- Batasan fungsi (Tabel 6.2) ----------
    def answer(self, question):
        text = str(question or "").strip()
        if not text:
            return {"dalam_lingkup": False, "jawaban": "Tulis dulu pertanyaannya."}
        if self.TOPIC.search(text):
            self.logger.record("tanya_ukuran")
            return {"dalam_lingkup": True, "jawaban": "Isi usia, tinggi, berat, jenis kelamin, dan preferensi pemasangan, "
                                                      "lalu tekan Rekomendasikan. Saya akan menampilkan ukuran utama, alternatif, dan tingkat keyakinannya."}
        self.logger.record("di_luar_lingkup")
        return {"dalam_lingkup": False, "jawaban": "Maaf, saya hanya bisa membantu rekomendasi ukuran pakaian."}
