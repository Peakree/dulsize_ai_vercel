# DULSIZE AI

## Menjalankan (Python 3.11 atau lebih baru)
    pip install -r requirements.txt
    python app.py              # http://127.0.0.1:5000
    python app.py --https      # https://127.0.0.1:5000 (peringatan sertifikat itu wajar)
Jangan buka static/index.html langsung; butuh server.
Kalau model.pkl gagal dimuat, jalankan `python train.py` (sekitar 10 menit).

## Menguji
    python -m unittest -v tests/test_agen.py
    python tests/uji_beban.py        # saat app.py berjalan

## Latih ulang berkala (tahap Learn)
    python train.py
Umpan balik di data/feedback.csv ikut masuk data latih. Server memuat model baru otomatis.
Jadwalkan mingguan dengan Task Scheduler (Windows) atau cron: `0 2 * * 0 cd /path/dulsize_ai && python train.py`

## Docker (belum dites)
    docker compose up --build    # https://localhost

## Isi
| File | Isi |
|---|---|
| agent.py | Modul agen: validator, preprocessor, predictor, evaluator, composer, fallback, logger |
| static/index.html | Halaman toko (rak baju); tombol Find My Size membuka static/ukuran.html |
| static/ukuran.html | Aplikasi "Temukan ukuran saya"; potongan datang dari toko: Reguler Size (standar), Oversize Reguler dan Oversize Boxy (longgar, ukuran naik satu) |
| app.py | /recommend, /feedback, /ask, /health |
| train.py | Pembersihan data, GA, perbandingan 4 algoritma |
| brands.json | Karakteristik potongan per brand. minimal_di_bawah_lokal = 0: ukuran luar murni dari model luar; 1 = dipaksa di bawah lokal |
| docs/KESESUAIAN_PROPOSAL.md | Status tiap poin proposal |
| laporan_evaluasi.md | Hasil evaluasi |
