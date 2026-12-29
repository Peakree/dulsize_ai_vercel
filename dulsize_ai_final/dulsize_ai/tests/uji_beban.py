"""NFR-01 dan NFR-04: jalankan `python app.py` di terminal lain, lalu `python tests/uji_beban.py`."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000") + "/recommend"
BODY = json.dumps(dict(brand="lokal", age="25", height="170", weight="65", fit="standar", gender="Laki-laki")).encode()


def one(_):
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, BODY, {"Content-Type": "application/json"}), timeout=30) as r:
            body = json.load(r)
        ok, cadangan = True, any("Mode Cadangan" in m for m in body["message"])
    except Exception:
        ok, cadangan = False, False
    return ok, cadangan, time.perf_counter() - t


total, start = 1000, time.perf_counter()
with ThreadPoolExecutor(100) as pool:
    hasil = list(pool.map(one, range(total)))
durasi = time.perf_counter() - start
lat = sorted(h[2] for h in hasil)
print(f"{total} permintaan, 100 bersamaan: gagal {sum(not h[0] for h in hasil)}, mode cadangan {sum(h[1] for h in hasil)}")
print(f"P50 {lat[total // 2]:.2f} detik, P95 {lat[int(total * .95)]:.2f} detik, throughput {total / durasi:.0f} permintaan/detik")
