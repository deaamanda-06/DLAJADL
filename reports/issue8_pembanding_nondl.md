# Issue #8 — Pembanding Non-Deep Learning Tim 02

## Tujuan

Menyediakan pembanding non-deep learning untuk kasus estimasi tinggi air pada wadah B dari citra menggunakan data primer meja uji.

## Dataset dan protokol eksperimen

- Dataset: `data/cropped_blok_mm/dataset.npz`
- Data hash: `417c70ad079cdb5a`
- Satuan target: mm
- Train: 125 frame, 25 kondisi, blok 1
- Validation: 123 frame, 25 kondisi, blok 2
- Test: tidak digunakan untuk pelatihan maupun evaluasi model
- Perangkat: CPU laptop

## Metode awal

Metode awal menggunakan profil kecerahan per baris dari citra grayscale. Profil dihaluskan menggunakan moving average, kemudian posisi kandidat garis air ditentukan berdasarkan gradien kecerahan terbesar. Posisi tersebut digunakan sebagai fitur regresi linear.

Hasil diagnosis menunjukkan:

- Korelasi posisi terhadap tinggi air pada train: 0,049435.
- Korelasi posisi terhadap tinggi air pada validation: 0,022716.
- Posisi kandidat pada validation terkonsentrasi pada baris 190–213 piksel.
- Prediksi tinggi air hanya berada pada rentang 49,48–50,90 mm.

Temuan tersebut menunjukkan bahwa fitur posisi kandidat garis air yang dihasilkan implementasi awal belum mampu merepresentasikan variasi tinggi air dengan baik.

## Metode alternatif

Ridge Regression digunakan sebagai alternatif non-DL dengan 1.008 fitur yang terdiri atas:

- 784 fitur piksel grayscale hasil pengecilan citra menjadi 28 × 28.
- 224 fitur profil kecerahan per baris.

Standardisasi dan Ridge diterapkan dalam satu pipeline. Pemilihan alpha menggunakan GridSearchCV dengan GroupKFold sebanyak lima fold berdasarkan kondisi pada data train.

Alpha terbaik dari kandidat yang diuji adalah 1,0 dengan CV MAE sebesar 21,043751 mm. Tidak ditemukan kondisi yang tumpang tindih antara fold pelatihan dan validasi internal.

## Hasil eksperimen

| Metode | MAE (mm) | RMSE (mm) | R² |
|---|---:|---:|---:|
| Posisi garis air + regresi linear | 24,913335 | 28,414566 | -0,000081 |
| Ridge Regression | 13,936531 | 19,781331 | 0,515310 |
| Tebak rata-rata train | 24,994146 | — | — |
| Tebak median train | 25,162601 | — | — |

Ridge menghasilkan penurunan MAE sekitar 44,06% dibandingkan metode awal pada dataset dan split yang sama.

## Justifikasi perubahan metode

Penggunaan Ridge didasarkan pada keterbatasan fitur posisi kandidat garis air pada implementasi awal. Ridge memanfaatkan informasi visual yang lebih luas melalui fitur piksel grayscale dan profil kecerahan tanpa menggunakan arsitektur deep learning.

Metode awal tetap dipertahankan sebagai pembanding sesuai tugas, sedangkan Ridge disediakan sebagai pembanding alternatif dengan dukungan hasil eksperimen.

## Keterbatasan

Cross-validation internal hanya menggunakan kondisi dari satu blok pelatihan sehingga belum mengukur generalisasi antarblok secara menyeluruh. Penyebab fisik kesalahan deteksi kandidat garis air belum dikonfirmasi melalui inspeksi visual. Data test belum dievaluasi.

Penggunaan dataset berbasis blok sebagai protokol resmi tim masih memerlukan konfirmasi persetujuan pembimbing.

## Reproduksi

```bash
python models/123450043/baseline_blok.py
python models/123450043/baseline_ridge_blok.py
```

Hasil eksperimen tersedia pada:

- `results/baseline/blok_mm/`
- `results/baseline/ridge_blok_mm/`

## Kesimpulan

Ridge Regression memberikan performa validasi yang lebih baik daripada implementasi regresi linear berbasis posisi kandidat garis air, dengan tetap memenuhi karakteristik metode pembanding non-deep learning.