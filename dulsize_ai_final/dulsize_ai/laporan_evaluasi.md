# Evaluasi model (data unik, uji 20%)

## lokal
Data: {'awal': 119734, 'nilai_kosong_dibuang': 581, 'pencilan_dibuang': 91, 'duplikat_dibuang': 92147, 'bersih': 26915}. Latih 21532, uji 5383.

| Algoritma | Akurasi tepat | Toleransi ±1 | Weighted F1 | Waktu latih/optimasi |
|---|---|---|---|---|
| K-Nearest Neighbors | 38.42% | 71.78% | 37.75% | 1 detik |
| Decision Tree | 41.00% | 74.31% | 41.01% | 1 detik |
| Random Forest (grid search) | 40.89% | 70.96% | 37.33% | 12 detik |
| Random Forest + GA | 41.71% | 73.99% | 41.03% | 160 detik |

Konfigurasi GA: {'n_estimators': 50, 'max_depth': 5, 'min_samples_leaf': 2, 'max_features': 2}, fitur ['weight', 'age', 'height'], 20 generasi.

Confusion matrix (baris = asli, kolom = prediksi): XXS, S, M, L, XL, XXL, XXXL
```
  173   250    74     7     2     0     1
  126   306   291    49    21     0    14
   33   233   353   190   108     0    45
    4    68   266   170   201     0   121
    3    30   183   171   244     0   299
    0     0     1     2     3     0     7
    5     7    68    81   174     0   999
```

## luar
Data: {'awal': 120000, 'nilai_kosong_dibuang': 0, 'pencilan_dibuang': 0, 'duplikat_dibuang': 81739, 'bersih': 38261}. Latih 30608, uji 7653.

| Algoritma | Akurasi tepat | Toleransi ±1 | Weighted F1 | Waktu latih/optimasi |
|---|---|---|---|---|
| K-Nearest Neighbors | 39.72% | 91.47% | 39.85% | 3 detik |
| Decision Tree | 42.18% | 92.13% | 41.97% | 2 detik |
| Random Forest (grid search) | 42.74% | 93.47% | 42.42% | 14 detik |
| Random Forest + GA | 42.78% | 93.57% | 42.77% | 146 detik |

Konfigurasi GA: {'n_estimators': 75, 'max_depth': 5, 'min_samples_leaf': 2, 'max_features': None}, fitur ['weight', 'age', 'height'], 14 generasi.

Confusion matrix (baris = asli, kolom = prediksi): XXS, S, M, L, XL, XXL, XXXL
```
  380   490    60     1     0     0     0
  227   743   563    71     0     0     0
   16   427   791   459    59     2     0
    0    46   491   660   233    58     0
    0     0    80   418   283   211     1
    0     0     1    81   205   336    34
    0     0     0     0    16   129    81
```
