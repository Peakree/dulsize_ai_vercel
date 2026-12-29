# Kesesuaian aplikasi dengan proposal DULSIZE AI

Status: **Ada** = diterapkan dan dites. **Belum dites** = file ada, belum bisa dijalankan. **Belum tercapai** = target tidak terpenuhi.

## Fungsional dan agen
| Proposal | Status | Letak / bukti |
|---|---|---|
| Form tinggi, berat, usia, gender, preferensi (Bab 2.1) | Ada | static/index.html |
| Satu rekomendasi ukuran dari ML (2.2) | Ada | agent.py, SizeModel |
| Visual tubuh dengan label bahu, lengan, lebar (2.3) | Ada | static/index.html |
| Utility based learning agent, Perceive-Decide-Act-Learn (5.5, 6.2) | Ada | SizeAgent |
| Modul pada Gambar 4.1 dan Tabel 4.2 | Ada | agent.py (satu kelas per modul) |
| Diagram kelas 5.1 | Ada | agent.py, train.py |
| REST API, POST /recommend (5.2) | Ada | app.py |
| Pembersihan data, buang duplikat, StandardScaler (5.4.1) | Ada | train.py |
| Algoritma Genetik t=3, Pc=0,80, Pm=0,05, 50 generasi / 10 stagnan (5.4.2) | Ada (ditambah elitisme) | train.py |
| Split 80/20 stratified, 4 algoritma (5.4.3) | Ada | laporan_evaluasi.md |
| model.pkl, StandardScaler, LabelEncoder (5.4.4) | Ada | train.py, SizeModel.save |
| Keyakinan tinggi/sedang/rendah, XXL, luar rentang, ukuran berimbang (5.5.3) | Ada | ConfidenceEvaluator |
| Fallback IMT saat model gagal atau timeout (5.5.4) | Ada | FallbackRule, batas 1,5 detik |
| Skenario Tabel 6.2 | Ada | tests/test_agen.py (17 tes lolos) |
| Menolak pertanyaan di luar ukuran (Tabel 6.2) | Ada di API saja | POST /ask. Antarmuka memakai form (chat bot opsional, Tabel 4.1), jadi tidak ada kolom tanya |

## Non-fungsional
| ID | Status | Hasil |
|---|---|---|
| NFR-01 respons < 2 detik | Ada | P95 0,84 detik (1000 permintaan, 100 bersamaan, di server uji) |
| NFR-02 tepat >= 50%, ±1 >= 80% | **Belum tercapai** | lokal 41,7% / 74,0%; luar 42,8% / 93,6% |
| NFR-03 ketersediaan 99% | Belum dites | ada /health dan restart otomatis; uptime harus dipantau |
| NFR-04 stateless, >= 100 bersamaan | Ada | 0 gagal, sekitar 130 permintaan/detik |
| NFR-05 keandalan | Ada | tes input rusak, model hilang, timeout |
| NFR-06 privasi dan HTTPS | Ada | log tanpa identitas; `python app.py --https` |
| NFR-07 selesai < 1 menit, SUS | Belum dites | isi docs/SUS.md dengan responden asli |
| NFR-08 latih ulang tanpa ubah antarmuka, versi model | Ada | model dimuat ulang otomatis; /health |
| NFR-09 keyakinan dan alternatif | Ada | tampil di hasil |
| Docker, proxy HTTPS, auto scaling (3.2, 4.4) | Belum dites | Dockerfile, docker-compose.yml, deploy/ |
| Akurasi 85-90% (3.3) | **Belum tercapai** | tidak realistis dengan 3 fitur; bertentangan dengan NFR-02 |

## Yang perlu direvisi di proposal
1. Tabel 5.3: ganti dengan angka di laporan_evaluasi.md.
2. NFR-02 dan 3.3: samakan targetnya dengan hasil pengukuran.
3. Bab 5.3 dan 6.1: model lokal dilatih dari final_test.csv (119.734 baris, 26.915 unik) dan model luar dari brand_luar.csv (120.000 baris, 38.261 unik). Tulis sumber asli tiap file sesuai kenyataan.
4. Preferensi slim menggeser peluang satu ukuran lebih kecil, longgar satu ukuran lebih besar; tuliskan aturan ini di 5.5 dan pseudocode 5.6.
5. 5.5.3: ukuran lebih kecil untuk Slim/Regular, lebih besar untuk Oversized.
6. 1.4: keluaran 7 kelas XXS-XXXL, bukan 6 kelas XS-XXL.
7. 3.1 menyebut KNN/SVM; aplikasi memakai Random Forest. Uptime 99% vs 99,9% dan latensi 2 vs 1,5 detik perlu disamakan.
8. Sitasi [8] di teks (Gupta & Sharma) tidak sama dengan daftar pustaka.
9. Isi [Tanggal] pada daftar versi, dan pastikan sumber data yang ditulis (Google Form) sesuai kenyataan.
