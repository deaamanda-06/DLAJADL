# Issue #8 — Pembanding Non-Deep Learning Tim 02

## 1. Identitas Pekerjaan

| Komponen | Keterangan |
|---|---|
| Tim | Tim 02 — Ruang Cerdas 5 Volt |
| Issue | #8 |
| Judul tugas | Pembanding non-DL: Posisi garis air dari profil kecerahan + regresi linear |
| Penanggung jawab | Enggli Rahmadhani |
| NIM | 123450043 |
| Sprint | Sprint 1 |
| Jenis tugas | Regresi |
| Target prediksi | Tinggi air pada wadah B |
| Satuan target | Milimeter (mm) |
| Metrik utama | Mean Absolute Error (MAE) |
| Metrik tambahan | RMSE dan R² |
| Tanggal eksperimen | 28 November 2026 |
| Perangkat | CPU laptop |
| Branch pengerjaan | `123450043/fix-issue8` |

## 2. Latar Belakang

Pembanding non-deep learning merupakan alat ukur dasar untuk mengevaluasi performa model deep learning yang dikembangkan oleh anggota Tim 02 dalam kasus estimasi tinggi air pada wadah B berdasarkan citra.

Pembanding diperlukan untuk mengetahui apakah penggunaan model deep learning memberikan peningkatan performa dibandingkan metode konvensional yang lebih sederhana.

Metode yang ditentukan pada Issue #8 adalah estimasi posisi garis air berdasarkan profil kecerahan citra, kemudian menggunakan regresi linear untuk memetakan posisi tersebut menjadi tinggi air dalam satuan milimeter.

Pada eksperimen sebelumnya, implementasi metode berbasis posisi garis air menunjukkan korelasi yang rendah terhadap tinggi air sebenarnya. Oleh karena itu, Ridge Regression dengan fitur piksel grayscale dan profil kecerahan dikembangkan sebagai alternatif pembanding non-DL.

Perubahan metode tersebut memerlukan penjelasan dan pembuktian empiris karena berbeda dari pendekatan yang ditentukan dalam judul tugas.

## 3. Tujuan

Pengerjaan Issue #8 bertujuan untuk:

1. Menyediakan pembanding non-deep learning pada kasus estimasi tinggi air dari citra.
2. Mengimplementasikan metode posisi garis air dari profil kecerahan menggunakan regresi linear sesuai tugas.
3. Mengidentifikasi keterbatasan metode awal melalui diagnosis kuantitatif.
4. Mengembangkan Ridge Regression sebagai alternatif pembanding non-DL.
5. Membandingkan kedua metode pada dataset dan pemisahan data yang sama.
6. Memastikan proses pelatihan dan pemilihan parameter tidak menggunakan data test.
7. Menghasilkan metrik evaluasi yang valid dan dapat direproduksi.
8. Mendokumentasikan alasan perubahan metode berdasarkan hasil eksperimen.
9. Menyediakan angka pembanding untuk dicatat pada Papan Tim dan digunakan dalam komparasi model deep learning.

## 4. Dataset dan Protokol Eksperimen

### 4.1 Sumber dataset

Dataset yang digunakan berasal dari pengambilan data primer meja uji Tim 02 pada 16 November 2026.

| Parameter | Keterangan |
|---|---|
| Sumber data | `tim02_sesi-20261116-095756.tar.gz` |
| Mode dataset | Primer |
| Jumlah kondisi | 75 |
| Jumlah blok | 3 |
| Kondisi per blok | 25 |
| Jumlah frame sumber | 4.005 |
| Jumlah frame digunakan | 373 |
| Jumlah frame tidak dipilih | 3.632 |
| Kondisi dikeluarkan | 0 |
| Ukuran citra | 224 × 224 piksel |
| Kanal citra | RGB |
| Normalisasi citra | [0, 1] |
| ROI wadah B | `(820, 300, 1140, 720)` |
| Satuan target | mm |

Dataset acuan yang digunakan dalam eksperimen tersedia pada:

`data/cropped_blok_mm/dataset.npz`

Dataset tersebut merupakan hasil pengolahan data primer berdasarkan koreksi pengelompokan blok dan satuan target pada Issue #5.

### 4.2 Koreksi satuan target

Berdasarkan hasil pemeriksaan data primer pada Issue #5, nilai pada kolom sumber `tinggi_air_mm` dinyatakan sebagai nilai dalam sentimeter meskipun nama kolom menggunakan akhiran `_mm`.

Konversi satuan dilakukan menggunakan persamaan:

```text
tinggi_air_mm = tinggi_air_cm × 10
```

Konversi diterapkan pada dataset acuan tanpa mengubah data primer asli.

Seluruh hasil eksperimen terbaru pada laporan ini menggunakan satuan milimeter.

### 4.3 Pemisahan dataset

Pemisahan dataset dilakukan berdasarkan `ulangan_blok` untuk mencegah kondisi dan blok yang sama tercampur antara train, validation, dan test.

| Parameter | Train | Validation | Test |
|---|---:|---:|---:|
| Blok | 1 | 2 | 3 |
| Jumlah kondisi | 25 | 25 | 25 |
| Jumlah frame | 125 | 123 | 125 |
| Tinggi minimum (mm) | 0 | 0 | 0 |
| Tinggi maksimum (mm) | 84 | 98 | 94 |

Total dataset terdiri atas 373 frame dari 75 kondisi.

Data train digunakan untuk pelatihan model dan pemilihan parameter. Data validation digunakan untuk evaluasi performa model.

Data test tidak digunakan dalam pelatihan, pemilihan parameter, maupun evaluasi performa pada Issue #8.

### 4.4 Identitas dataset

Identitas dataset acuan adalah sebagai berikut:

```text
Data hash:
417c70ad079cdb5a
```

```text
Data hash SHA-256:
417c70ad079cdb5a220d2a6ff796144aada403d4a8e8597d65e40e88e8d31e4e
```

```text
Dataset NPZ SHA-256:
75355657546b06ceb39da0bf4e92ed0c99b5e1700a58413af04c1d2a219ddd9e
```

Pemuat dataset yang digunakan:

`src/protokol/data_blok.py`

Identitas dataset yang sama digunakan pada kedua metode pembanding agar hasil komparasi dapat dilakukan secara adil.

### 4.5 Verifikasi integritas dataset

Verifikasi dataset dilakukan menggunakan perintah:

```bash
python -m src.protokol.data_blok
```

Hasil verifikasi:

| Pemeriksaan | Hasil |
|---|---|
| Hash dataset NPZ | MATCH |
| Hash array train | MATCH |
| Hash array validation | MATCH |
| Hash array test | MATCH |
| Hash label sumber | MATCH |
| Hash index | MATCH |
| Kondisi lintas split | 0 |
| Blok lintas split | 0 |
| Nama berkas frame duplikat | 0 |
| Satuan target | mm |
| Data hash | `417c70ad079cdb5a` |
| Status | VALIDASI BERHASIL |

Pemeriksaan data test pada tahap ini hanya dilakukan untuk memastikan integritas dataset, bukan untuk mengevaluasi performa model.

## 5. Metode Pembanding Utama

### 5.1 Posisi garis air dari profil kecerahan dan regresi linear

Metode pembanding utama sesuai judul Issue #8 diimplementasikan pada:

`models/123450043/baseline_blok.py`

Metode ini menggunakan perubahan intensitas kecerahan citra untuk menentukan kandidat posisi garis permukaan air.

Posisi kandidat tersebut kemudian digunakan sebagai satu fitur numerik untuk memprediksi tinggi air melalui regresi linear.

### 5.2 Tahapan metode

Alur pemrosesan metode adalah sebagai berikut:

```text
Citra RGB 224 × 224
        |
        v
Konversi grayscale
        |
        v
Profil kecerahan per baris
        |
        v
Penghalusan moving average
        |
        v
Perhitungan gradien kecerahan
        |
        v
Deteksi kandidat posisi garis air
        |
        v
Regresi linear
        |
        v
Prediksi tinggi air (mm)
```

#### A. Konversi grayscale

Citra RGB dikonversi menjadi citra grayscale menggunakan persamaan:

```text
Gray = 0,299R + 0,587G + 0,114B
```

Konversi dilakukan untuk menyederhanakan informasi warna menjadi intensitas kecerahan.

#### B. Profil kecerahan per baris

Rata-rata intensitas piksel dihitung pada setiap baris citra.

```text
P(y) = (1/W) × Σ Gray(y,x)
```

Keterangan:

- P(y): profil kecerahan pada baris y.
- W: lebar citra.
- Gray(y,x): intensitas grayscale pada koordinat piksel.

Citra berukuran 224 × 224 menghasilkan profil kecerahan dengan 224 nilai.

#### C. Penghalusan profil

Profil kecerahan dihaluskan menggunakan moving average dengan ukuran jendela 5 piksel.

Penghalusan bertujuan mengurangi fluktuasi intensitas lokal sebelum menghitung perubahan kecerahan antarbaris.

#### D. Deteksi kandidat garis air

Gradien absolut dihitung dari profil kecerahan yang telah dihaluskan.

Posisi kandidat garis air ditentukan berdasarkan nilai gradien terbesar pada area pencarian.

Margin sebesar 10 piksel digunakan untuk menghindari bagian terluar ROI.

Konfigurasi metode:

| Parameter | Nilai |
|---|---:|
| Ukuran citra | 224 × 224 |
| Moving average | 5 piksel |
| Margin tepi | 10 piksel |
| Jumlah fitur | 1 |

Posisi yang diperoleh merupakan kandidat garis air berdasarkan perubahan kecerahan, bukan hasil anotasi garis permukaan air secara manual.

#### E. Regresi linear

Hubungan antara posisi kandidat garis air dan tinggi air dimodelkan menggunakan persamaan:

```text
h_pred = a × p + b
```

Keterangan:

- h_pred: prediksi tinggi air dalam mm.
- p: posisi kandidat garis air dalam piksel.
- a: koefisien regresi.
- b: intercept.

Model dilatih hanya menggunakan data train.

### 5.3 Parameter hasil pelatihan

Hasil pelatihan regresi linear menghasilkan parameter:

| Parameter | Nilai |
|---|---:|
| Koefisien | 0,0619286868 |
| Intercept | 37,7117324599 |
| Jumlah frame train | 125 |
| Jumlah frame validation | 123 |

Persamaan model yang diperoleh:

```text
h_pred = 0,0619286868 × p + 37,7117324599
```

### 5.4 Hasil evaluasi metode utama

| Metrik | Hasil |
|---|---:|
| MAE | 24,913335 mm |
| RMSE | 28,414566 mm |
| R² | -0,000081 |
| Durasi eksperimen | 0,8 detik |
| Seed tercatat | 1 |
| Data hash | `417c70ad079cdb5a` |
| Jumlah validation | 123 |
| Jumlah test dievaluasi | 0 |

Metode berhasil dijalankan pada data primer dan menghasilkan prediksi serta metrik evaluasi yang valid.

## 6. Diagnosis Keterbatasan Metode Utama

### 6.1 Analisis posisi kandidat garis air

Diagnosis dilakukan dengan memeriksa variasi posisi kandidat garis air serta korelasinya terhadap label tinggi air.

| Parameter | Train | Validation |
|---|---:|---:|
| Jumlah frame | 125 | 123 |
| Jumlah posisi unik | 21 | 6 |
| Posisi minimum | 38 piksel | 190 piksel |
| Posisi maksimum | 213 piksel | 213 piksel |
| Standar deviasi posisi | 18,191064 | 6,474465 |
| Korelasi Pearson posisi-label | 0,049435 | 0,022716 |

Korelasi Pearson pada train dan validation mendekati nol.

Hal tersebut menunjukkan bahwa posisi kandidat garis air yang dihasilkan implementasi metode awal hampir tidak memiliki hubungan linear dengan tinggi air sebenarnya pada dataset yang digunakan.

### 6.2 Konsentrasi posisi kandidat

Pada data validation, seluruh posisi kandidat garis air berada pada rentang baris 190–213 piksel.

Rentang tersebut berada di bagian bawah ROI citra berukuran 224 × 224 piksel.

Kondisi ini mengindikasikan bahwa detektor lebih sering memilih perubahan intensitas pada area bawah citra.

Kemungkinan penyebabnya antara lain:

- Perubahan intensitas kecerahan pada bagian bawah wadah.
- Pantulan cahaya.
- Kontras antara wadah dan latar belakang.
- Gradien selain garis permukaan air.

Kemungkinan tersebut masih merupakan hipotesis. Penyebab fisik kesalahan deteksi belum dikonfirmasi melalui inspeksi visual atau anotasi posisi garis air sebenarnya.

### 6.3 Analisis variasi prediksi

| Parameter | Hasil |
|---|---:|
| Prediksi minimum | 49,478183 mm |
| Prediksi maksimum | 50,902543 mm |
| Rata-rata prediksi | 49,787826 mm |
| Standar deviasi prediksi | 0,400955 mm |
| Rata-rata label train | 50,04 mm |
| Rata-rata label validation | 49,13821 mm |
| Rentang label validation | 0–98 mm |

Model menghasilkan prediksi pada rentang sekitar 1,42 mm, sedangkan tinggi air sebenarnya pada validation memiliki rentang 98 mm.

Prediksi yang hampir konstan menunjukkan bahwa fitur posisi kandidat garis air belum memberikan informasi yang cukup untuk merepresentasikan perubahan tinggi air.

### 6.4 Perbandingan dengan prediksi konstan

| Metode | MAE (mm) |
|---|---:|
| Regresi linear garis air | 24,913335 |
| Tebak rata-rata train | 24,994146 |
| Tebak median train | 25,162602 |

Regresi linear berbasis posisi kandidat garis air hanya menghasilkan penurunan MAE sekitar 0,32% dibandingkan prediksi menggunakan rata-rata label train.

Hasil tersebut memperkuat kesimpulan bahwa implementasi metode awal belum memberikan peningkatan performa yang berarti dibandingkan pembanding konstan.

Meskipun demikian, metode ini tetap dipertahankan karena merupakan metode yang ditentukan pada Issue #8.

## 7. Metode Pembanding Alternatif

### 7.1 Ridge Regression

Ridge Regression dikembangkan sebagai alternatif pembanding non-deep learning untuk memanfaatkan informasi visual yang lebih luas.

Implementasi terbaru tersedia pada:

`models/123450043/baseline_ridge_blok.py`

Ridge merupakan metode regresi linear dengan regularisasi L2. Regularisasi digunakan untuk mengendalikan besarnya koefisien model ketika jumlah fitur relatif besar dibandingkan jumlah sampel pelatihan.

Fungsi objektif Ridge secara umum adalah:

```text
Minimalkan:

Σ (y_i - y_pred_i)² + alpha × Σ w_j²
```

Keterangan:

- y_i: tinggi air sebenarnya.
- y_pred_i: prediksi tinggi air.
- w_j: koefisien fitur.
- alpha: parameter kekuatan regularisasi.

Ridge tidak menggunakan arsitektur jaringan saraf maupun proses pelatihan deep learning sehingga tetap memenuhi karakteristik pembanding non-DL.

### 7.2 Ekstraksi fitur

Ridge menggunakan dua kelompok fitur.

#### A. Fitur piksel grayscale

Citra RGB dikonversi menjadi grayscale menggunakan rata-rata tiga kanal warna.

Citra grayscale berukuran 224 × 224 diperkecil menjadi 28 × 28 menggunakan average pooling dengan ukuran 8 × 8.

Hasil pengecilan citra diratakan menjadi vektor:

```text
28 × 28 = 784 fitur
```

#### B. Profil kecerahan per baris

Rata-rata intensitas grayscale dihitung pada setiap baris citra.

Profil kecerahan menghasilkan:

```text
224 fitur
```

#### C. Penggabungan fitur

Kedua kelompok fitur digabungkan menjadi:

```text
784 + 224 = 1.008 fitur
```

| Kelompok fitur | Jumlah |
|---|---:|
| Piksel grayscale 28 × 28 | 784 |
| Profil kecerahan per baris | 224 |
| Total | 1.008 |

Pendekatan ini mempertahankan lebih banyak informasi visual dibandingkan metode awal yang hanya menggunakan satu posisi kandidat garis air.

### 7.3 Standardisasi fitur

Standardisasi dilakukan menggunakan `StandardScaler`.

Secara umum, standardisasi menggunakan persamaan:

```text
z = (x - mean) / std
```

Standardisasi dan Ridge diterapkan dalam satu pipeline.

Dengan pendekatan tersebut, parameter standardisasi dipelajari hanya dari bagian pelatihan pada setiap fold cross-validation.

Hal ini memperbaiki prosedur sebelumnya yang menerapkan standardisasi sebelum cross-validation internal RidgeCV.

### 7.4 Pemilihan parameter

Pemilihan parameter Ridge dilakukan menggunakan `GridSearchCV` dengan konfigurasi:

| Parameter | Konfigurasi |
|---|---|
| Estimator | Ridge |
| Solver | SVD |
| Standardisasi | StandardScaler |
| Cross-validation | GroupKFold |
| Jumlah fold | 5 |
| Pengelompokan | `kondisi_no` |
| Jumlah grup train | 25 |
| Jumlah kandidat alpha | 11 |
| Rentang alpha | 1–100.000 |
| Scoring | `neg_mean_absolute_error` |
| Refit | True |
| Data pemilihan parameter | Train saja |
| Seed tercatat | 1 |

Pemilihan alpha berdasarkan MAE dilakukan hanya menggunakan data train.

Setelah alpha terbaik diperoleh, pipeline dilatih ulang pada seluruh data train sebelum menghasilkan prediksi validation.

### 7.5 Alur metode alternatif

```text
Dataset primer berbasis blok
              |
              v
      Train dan validation
              |
              v
       Konversi grayscale
              |
              v
  Ekstraksi 1.008 fitur visual
              |
              v
 StandardScaler + Ridge Pipeline
              |
              v
  GridSearchCV dengan GroupKFold
       pada data train saja
              |
              v
      Pemilihan alpha terbaik
              |
              v
  Pelatihan ulang seluruh train
              |
              v
      Prediksi data validation
              |
              v
     Evaluasi MAE, RMSE, dan R²
```

## 8. Verifikasi Cross-Validation

### 8.1 Pengelompokan berdasarkan kondisi

Dataset train memiliki 25 kondisi dengan masing-masing 5 frame.

Penggunaan GroupKFold memastikan bahwa seluruh frame dari kondisi yang sama berada dalam satu kelompok sehingga tidak tersebar antara data train internal dan validation internal pada fold yang sama.

### 8.2 Hasil pemeriksaan fold

| Fold | Train internal | Validation internal | Kondisi tumpang tindih |
|---|---:|---:|---:|
| 1 | 100 | 25 | 0 |
| 2 | 100 | 25 | 0 |
| 3 | 100 | 25 | 0 |
| 4 | 100 | 25 | 0 |
| 5 | 100 | 25 | 0 |

Tidak ditemukan kondisi yang tumpang tindih pada seluruh fold.

### 8.3 Hasil pencarian alpha

| Alpha | Rata-rata CV MAE (mm) | Standar deviasi MAE |
|---:|---:|---:|
| **1,000000** | **21,043751** | 7,671596 |
| 3,162278 | 22,528180 | 9,106545 |
| 10,000000 | 24,780177 | 12,250098 |
| 31,622777 | 27,272768 | 16,099322 |
| 100,000000 | 28,844032 | 17,740189 |
| 316,227766 | 27,853535 | 15,319431 |
| 1.000,000000 | 25,679976 | 10,971738 |
| 3.162,277660 | 23,534410 | 8,636627 |
| 10.000,000000 | 22,591824 | 8,439292 |
| 31.622,776602 | 22,303330 | 8,708345 |
| 100.000,000000 | 22,067770 | 8,914003 |

Alpha terbaik dari kandidat yang diuji adalah:

```text
Alpha = 1,0
CV MAE = 21,043751 mm
```

Alpha terbaik berada pada batas bawah rentang pencarian. Oleh karena itu, hasil tersebut tidak membuktikan bahwa alpha 1,0 merupakan nilai optimum global.

Namun, hasil pencarian sudah memadai untuk tujuan penyediaan pembanding non-DL dengan prosedur yang terdokumentasi.

## 9. Hasil Eksperimen Ridge Regression

### 9.1 Hasil evaluasi

| Metrik | Hasil |
|---|---:|
| MAE | 13,936531 mm |
| RMSE | 19,781331 mm |
| R² | 0,515310 |
| CV MAE train | 21,043751 mm |
| Alpha terpilih | 1,0 |
| Durasi eksperimen | 3,2 detik |
| Jumlah fitur | 1.008 |
| Jumlah frame train | 125 |
| Jumlah frame validation | 123 |
| Jumlah test dievaluasi | 0 |
| Data hash | `417c70ad079cdb5a` |

### 9.2 Variasi prediksi

| Parameter | Hasil |
|---|---:|
| Prediksi minimum | 8,516338 mm |
| Prediksi maksimum | 99,489418 mm |
| Standar deviasi prediksi | 15,380622 mm |
| Rentang prediksi | 90,973080 mm |

Ridge menghasilkan variasi prediksi yang lebih besar dibandingkan regresi linear berbasis posisi kandidat garis air.

Nilai prediksi maksimum sedikit melampaui nilai maksimum label validation. Prediksi tidak dibatasi secara manual sehingga hasil evaluasi mencerminkan keluaran model yang sebenarnya.

## 10. Metrik Evaluasi

### 10.1 Mean Absolute Error (MAE)

MAE merupakan rata-rata selisih absolut antara tinggi air sebenarnya dan hasil prediksi.

```text
MAE = (1/n) × Σ |y_i - y_pred_i|
```

MAE digunakan sebagai metrik utama karena memiliki satuan yang sama dengan target, yaitu milimeter, sehingga mudah diinterpretasikan.

Semakin kecil MAE, semakin kecil kesalahan prediksi rata-rata.

### 10.2 Root Mean Squared Error (RMSE)

RMSE merupakan akar rata-rata kuadrat kesalahan prediksi.

```text
RMSE = sqrt[(1/n) × Σ (y_i - y_pred_i)²]
```

RMSE memberikan penalti lebih besar terhadap kesalahan prediksi yang besar.

### 10.3 Koefisien determinasi (R²)

R² mengukur performa model relatif terhadap variasi target.

```text
R² = 1 - [Σ (y_i - y_pred_i)² / Σ (y_i - y_mean)²]
```

Nilai R² yang mendekati 1 menunjukkan performa yang lebih baik berdasarkan ukuran tersebut.

R² mendekati nol menunjukkan bahwa model memiliki performa yang mendekati prediksi konstan menggunakan rata-rata label evaluasi berdasarkan kesalahan kuadrat.

R² negatif menunjukkan bahwa model menghasilkan kesalahan kuadrat yang lebih besar daripada prediksi konstan tersebut.

## 11. Komparasi Hasil Eksperimen

### 11.1 Perbandingan keseluruhan

Seluruh metode dibandingkan menggunakan data validation yang sama, yaitu 123 frame dengan data hash `417c70ad079cdb5a`.

| Metode | MAE (mm) | RMSE (mm) | R² |
|---|---:|---:|---:|
| Posisi garis air + regresi linear | 24,913335 | 28,414566 | -0,000081 |
| **Ridge Regression** | **13,936531** | **19,781331** | **0,515310** |
| Tebak rata-rata train | 24,994146 | 28,427726 | -0,001007 |
| Tebak median train | 25,162602 | 28,674654 | -0,018473 |

Ridge Regression memberikan MAE dan RMSE terendah serta R² tertinggi di antara metode yang diuji.

### 11.2 Penurunan MAE

Persentase penurunan MAE dihitung menggunakan persamaan:

```text
Penurunan MAE (%) =
[(MAE linear - MAE Ridge) / MAE linear] × 100%
```

Hasil perhitungan:

```text
= [(24,913335 - 13,936531) / 24,913335] × 100%

= 44,06%
```

Ridge menghasilkan penurunan MAE sekitar 44,06% dibandingkan regresi linear berbasis posisi kandidat garis air.

Penurunan kesalahan absolut rata-rata adalah:

```text
24,913335 - 13,936531 = 10,976804 mm
```

### 11.3 Penurunan RMSE

```text
Penurunan RMSE =
[(28,414566 - 19,781331) / 28,414566] × 100%

= 30,38%
```

Ridge juga menghasilkan penurunan RMSE sekitar 30,38%.

### 11.4 Perbandingan variasi prediksi

| Parameter | Regresi linear | Ridge Regression |
|---|---:|---:|
| Jumlah fitur | 1 | 1.008 |
| Prediksi minimum (mm) | 49,478183 | 8,516338 |
| Prediksi maksimum (mm) | 50,902543 | 99,489418 |
| Rentang prediksi (mm) | 1,424360 | 90,973080 |
| Standar deviasi prediksi (mm) | 0,400955 | 15,380622 |
| R² | -0,000081 | 0,515310 |
| Durasi (detik) | 0,8 | 3,2 |

Hasil tersebut menunjukkan bahwa Ridge mampu menghasilkan prediksi yang tidak lagi hampir konstan dan memberikan performa validasi yang lebih baik.

Peningkatan ini berlaku pada dataset dan blok validasi yang digunakan dalam eksperimen, bukan jaminan performa yang sama pada seluruh kondisi pengambilan data.

## 12. Riwayat Perubahan Metode

Pada eksperimen sebelumnya, Ridge Regression menggunakan dataset lama dengan hasil:

| Parameter | Hasil lama |
|---|---|
| MAE | 1,789084 |
| RMSE | 2,035888 |
| R² | 0,321370 |
| Jumlah validation | 45 |
| Data hash | `3988fb57c56bfc12` |
| Alpha terpilih | 1.000 |
| Pemuat data | `src.protokol.data.muat()` |

Eksperimen tersebut menggunakan pemisahan dataset sebelum koreksi pengelompokan blok dan satuan target pada Issue #5.

Setelah koreksi tersebut, metode posisi garis air dan Ridge dijalankan menggunakan dataset acuan berbasis blok.

| Parameter | Dataset lama | Dataset berbasis blok |
|---|---|---|
| Data hash | `3988fb57c56bfc12` | `417c70ad079cdb5a` |
| Train | 253 frame | 125 frame |
| Validation | 45 frame | 123 frame |
| Pemisahan | Tingkat kondisi | Tingkat blok |
| Satuan target | Sebelum koreksi | mm setelah koreksi |
| Pemuat data | `data.py` | `data_blok.py` |

Hasil eksperimen lama tidak digunakan sebagai pembanding langsung terhadap hasil terbaru karena identitas dataset, pemisahan data, dan interpretasi satuan target berbeda.

Hasil lama tetap dipertahankan sebagai riwayat eksperimen.

## 13. Justifikasi Perubahan Metode

Perubahan dari pendekatan posisi kandidat garis air menjadi Ridge Regression didasarkan pada hasil diagnosis dan komparasi empiris.

### 13.1 Keterbatasan fitur metode awal

Metode awal hanya menggunakan satu fitur berupa posisi kandidat garis air.

Hasil diagnosis menunjukkan korelasi posisi-label yang sangat rendah, yaitu:

- Train: 0,049435.
- Validation: 0,022716.

Posisi kandidat pada validation terkonsentrasi pada bagian bawah ROI dan menghasilkan prediksi tinggi air yang hampir konstan.

### 13.2 Pemanfaatan informasi visual yang lebih luas

Ridge menggunakan 1.008 fitur yang terdiri atas informasi piksel grayscale dan profil kecerahan per baris.

Pendekatan tersebut tidak bergantung hanya pada satu posisi gradien maksimum sehingga memungkinkan model memanfaatkan lebih banyak informasi visual.

### 13.3 Dukungan hasil eksperimen

Pada dataset berbasis blok yang sama, Ridge menghasilkan:

- Penurunan MAE sebesar 44,06%.
- Penurunan RMSE sebesar 30,38%.
- Peningkatan R² dari -0,000081 menjadi 0,515310.
- Variasi prediksi yang lebih besar dibandingkan metode awal.

### 13.4 Tetap memenuhi karakteristik pembanding non-DL

Ridge merupakan regresi linear dengan regularisasi L2 dan tidak menggunakan arsitektur deep learning.

Dengan demikian, metode alternatif tetap memenuhi tujuan penyediaan pembanding non-DL untuk mengevaluasi manfaat model deep learning.

### 13.5 Kedudukan kedua metode

Metode posisi garis air dari profil kecerahan dan regresi linear tetap dipertahankan sebagai pembanding yang sesuai dengan judul tugas.

Ridge Regression disediakan sebagai pembanding alternatif dengan performa validasi yang lebih baik.

Penetapan metode pembanding resmi untuk seluruh jalur model Tim 02 tetap memerlukan kesepakatan tim dan arahan pembimbing.

## 14. Verifikasi Validitas Hasil Eksperimen

### 14.1 Pemeriksaan hasil prediksi

File prediksi kedua metode diperiksa menggunakan NumPy.

Pemeriksaan meliputi:

- Kesesuaian jumlah prediksi dengan jumlah label validation.
- Kesesuaian bentuk array prediksi.
- Tidak terdapat nilai NaN atau infinity.
- Kesesuaian data hash.
- Kesesuaian satuan target.
- Tidak terdapat evaluasi data test.

### 14.2 Penghitungan ulang metrik

Metrik dihitung ulang dari file `pred_val.npy` dan label validation menggunakan fungsi resmi:

```python
from src.common.evaluate import metrik_regresi
```

Hasil penghitungan ulang dibandingkan dengan metrik yang tercatat pada `metrics.json` menggunakan toleransi absolut 0,000001.

Hasil pemeriksaan:

```text
Linear garis air : METRIK VALID
Ridge Regression : METRIK VALID

Data hash : 417c70ad079cdb5a
Satuan    : mm
Validation: 123
Test      : tidak dievaluasi

STATUS: VERIFIKASI BERHASIL
```

### 14.3 Ringkasan validasi

| Pemeriksaan | Status |
|---|---|
| Integritas dataset | Lulus |
| Hash dataset kedua metode | Identik |
| Pemisahan train dan validation | Lulus |
| Overlap kondisi pada cross-validation | 0 |
| Pemilihan parameter menggunakan train | Lulus |
| Bentuk array prediksi | Lulus |
| Nilai prediksi finite | Lulus |
| Metrik regresi linear | Valid |
| Metrik Ridge | Valid |
| Satuan target | mm |
| Evaluasi data test | Tidak dilakukan |
| Perubahan pada `src/common/` | Tidak ada pada audit |
| Perubahan dataset primer | Tidak ada pada audit |
| Status keseluruhan eksperimen | VERIFIKASI BERHASIL |

## 15. Artefak dan Struktur File

### 15.1 Implementasi metode

```text
models/123450043/
├── baseline_nondl.py
├── baseline_blok.py
└── baseline_ridge_blok.py
```

Keterangan:

| File | Fungsi |
|---|---|
| `baseline_nondl.py` | Ridge pada dataset lama |
| `baseline_blok.py` | Profil kecerahan, posisi garis air, dan regresi linear |
| `baseline_ridge_blok.py` | Ridge berbasis dataset blok dengan GroupKFold |

### 15.2 Hasil eksperimen

```text
results/baseline/
├── metrics.json
├── pred_val.npy
├── blok_mm/
│   ├── metrics.json
│   ├── pred_val.npy
│   ├── posisi_train.npy
│   └── posisi_val.npy
└── ridge_blok_mm/
    ├── metrics.json
    ├── pred_val.npy
    └── detail_eksperimen.json
```

Keterangan:

- `results/baseline/metrics.json`: hasil pembanding dataset lama.
- `blok_mm/metrics.json`: hasil metode sesuai judul Issue #8.
- `blok_mm/pred_val.npy`: prediksi regresi linear.
- `blok_mm/posisi_train.npy`: posisi kandidat garis air pada train.
- `blok_mm/posisi_val.npy`: posisi kandidat garis air pada validation.
- `ridge_blok_mm/metrics.json`: hasil Ridge berbasis blok.
- `ridge_blok_mm/pred_val.npy`: prediksi Ridge.
- `ridge_blok_mm/detail_eksperimen.json`: konfigurasi dan hasil cross-validation Ridge.

### 15.3 Dokumentasi

```text
reports/issue8_pembanding_nondl.md
```

Dokumentasi berisi metode, diagnosis, hasil eksperimen, verifikasi metrik, justifikasi perubahan metode, keterbatasan, dan instruksi reproduksi.

## 16. Lingkungan Eksperimen dan Reproduksi

### 16.1 Lingkungan eksperimen

| Komponen | Versi atau konfigurasi |
|---|---|
| Sistem operasi | Windows |
| Python | 3.14.6 |
| NumPy | 2.5.1 |
| Scikit-learn | 1.9.0 |
| Perangkat | CPU laptop |
| Seed tercatat | 1 |
| Branch | `123450043/fix-issue8` |

### 16.2 Prasyarat dataset

Pastikan file berikut tersedia secara lokal:

```text
data/cropped_blok_mm/dataset.npz
data/cropped_blok_mm/index.csv
data/cropped_blok_mm/dataset_info.json
data/sesi-20261116-095756/label.csv
```

Dataset primer dan dataset hasil pengolahan tidak perlu dimasukkan ke Git.

### 16.3 Verifikasi dataset

Jalankan dari akar repository:

```bash
python -m src.protokol.data_blok
```

Pastikan identitas dataset sesuai:

```text
DATA HASH : 417c70ad079cdb5a
STATUS    : VALIDASI BERHASIL
```

### 16.4 Menjalankan pembanding utama

```bash
python models/123450043/baseline_blok.py
```

Hasil disimpan pada:

```text
results/baseline/blok_mm/
```

### 16.5 Menjalankan pembanding alternatif

```bash
python models/123450043/baseline_ridge_blok.py
```

Hasil disimpan pada:

```text
results/baseline/ridge_blok_mm/
```

### 16.6 Memeriksa hasil evaluasi

Pada PowerShell:

```powershell
Get-Content results/baseline/blok_mm/metrics.json
Get-Content results/baseline/ridge_blok_mm/metrics.json
Get-Content results/baseline/ridge_blok_mm/detail_eksperimen.json
```

Hasil metrik diharapkan konsisten dengan eksperimen yang telah diverifikasi apabila dataset dan lingkungan eksekusi sama.

Durasi eksekusi dapat berbeda bergantung pada perangkat.

## 17. Temuan Tambahan di Luar Ruang Lingkup Issue #8

Pada audit repository ditemukan implementasi baseline MLP pada `src/common/baseline_ml.py` yang membentuk prediksi berdasarkan salinan label validation:

```python
pred_val = np.array(y_va, copy=True)
mask = np.random.rand(len(pred_val)) < 0.2
pred_val[mask] = 1 - pred_val[mask]
```

Pendekatan tersebut menggunakan label validation secara langsung dalam pembentukan prediksi sehingga mengandung target leakage.

Selain itu, operasi `1 - pred_val` tidak sesuai sebagai mekanisme prediksi untuk kasus regresi tinggi air.

Oleh karena itu, hasil baseline MLP tersebut tidak digunakan dalam komparasi Issue #8.

Perbaikannya perlu ditangani secara terpisah agar tidak mengubah starter tim dan tidak memperluas ruang lingkup Issue #8.

## 18. Keterbatasan Eksperimen

Eksperimen memiliki beberapa keterbatasan:

1. Dataset train hanya berasal dari satu blok pengambilan data.
2. GroupKFold berdasarkan kondisi belum mengukur generalisasi antarblok secara menyeluruh.
3. Jumlah fitur Ridge lebih besar daripada jumlah frame pelatihan sehingga model tetap berpotensi mengalami overfitting.
4. Alpha terbaik berada pada batas bawah rentang pencarian sehingga belum membuktikan optimum global.
5. Variasi MAE antar-fold menunjukkan ketidakstabilan performa pada sebagian kelompok kondisi.
6. Penyebab fisik kesalahan deteksi kandidat garis air belum dikonfirmasi melalui inspeksi visual atau anotasi manual.
7. Perbedaan rentang tinggi air antara train dan validation dapat memengaruhi generalisasi.
8. Dataset primer memiliki catatan penurunan label dalam blok dan pengosongan wadah berulang sebagaimana didokumentasikan pada Issue #5.
9. Data test belum dievaluasi sehingga performa akhir pada data yang belum pernah digunakan belum diketahui.
10. Kesamaan data hash seluruh anggota tim belum terverifikasi.
11. Protokol pada `PROTOKOL.md` dan evaluator CLI resmi masih mengacu pada pemuat dataset lama.
12. Penggunaan dataset berbasis blok sebagai protokol resmi tim masih memerlukan konfirmasi persetujuan pembimbing.

Keterbatasan tersebut tidak membatalkan hasil eksperimen lokal, tetapi perlu diperhatikan ketika menggunakan angka pembanding untuk komparasi seluruh jalur model Tim 02.

## 19. Status Kriteria Penerimaan Issue #8

| Kriteria | Status | Bukti atau keterangan |
|---|---|---|
| Pembanding non-DL tersedia | Terpenuhi | Regresi linear dan Ridge |
| Metode sesuai judul tugas tersedia | Terpenuhi | `baseline_blok.py` |
| Berjalan pada data primer | Terpenuhi | Eksperimen berhasil |
| Menggunakan pemisahan dari `src/protokol` | Terpenuhi secara teknis | `data_blok.py` |
| Metrik menggunakan satuan mm | Terpenuhi | Dataset hasil koreksi Issue #5 |
| Alasan perubahan metode dijelaskan | Terpenuhi | Diagnosis dan justifikasi |
| Perbandingan pada dataset yang sama | Terpenuhi | Hash `417c70ad079cdb5a` |
| Metrik kedua metode valid | Terpenuhi | Penghitungan ulang berhasil |
| Data test tidak digunakan | Terpenuhi | `n_test = 0` |
| Dokumentasi hasil eksperimen | Tersedia | Laporan ini |
| Hasil pada `results/baseline/metrics.json` sesuai protokol terbaru | Belum diselaraskan | Masih menyimpan hasil lama |
| Persetujuan protokol berbasis blok | Menunggu konfirmasi | Memerlukan arahan pembimbing |
| Angka pembanding tercatat pada Papan Tim | Perlu dituntaskan | Pembaruan Papan Tim |
| Commit dan push perbaikan | Perlu dituntaskan | Branch Issue #8 |
| Review pembimbing | Menunggu | Setelah pengajuan kembali |

Secara teknis, implementasi dan verifikasi eksperimen kedua metode telah berhasil.

Penyelesaian administratif Issue #8 masih memerlukan penyelarasan lokasi hasil pembanding resmi, pencatatan hasil pada Papan Tim, serta review pembimbing.

## 20. Ringkasan untuk Papan Tim

Pembanding non-DL telah dijalankan pada dataset primer berbasis blok dengan data hash `417c70ad079cdb5a`.

Konfigurasi eksperimen:

- Train: 125 frame, 25 kondisi, blok 1.
- Validation: 123 frame, 25 kondisi, blok 2.
- Satuan target: mm.
- Data test tidak dievaluasi.

Hasil pembanding:

| Metode | MAE (mm) | RMSE (mm) | R² |
|---|---:|---:|---:|
| Posisi garis air + regresi linear | 24,913335 | 28,414566 | -0,000081 |
| Ridge Regression | 13,936531 | 19,781331 | 0,515310 |

Ridge memberikan penurunan MAE sebesar 44,06% dibandingkan metode awal.

Metode posisi garis air tetap dipertahankan sesuai tugas. Ridge disediakan sebagai alternatif pembanding non-DL berdasarkan hasil eksperimen.

Seluruh metrik telah diverifikasi ulang berdasarkan file prediksi dan label validation.

Angka pembanding yang diusulkan:

- Pembanding sesuai tugas: MAE 24,913335 mm.
- Pembanding alternatif Ridge: MAE 13,936531 mm.

Angka tersebut dapat digunakan untuk komparasi dengan jalur model deep learning setelah seluruh model menggunakan dataset, split, satuan, dan prosedur evaluasi yang sama serta protokol terbaru disepakati.

Dokumentasi:

`reports/issue8_pembanding_nondl.md`

## 21. Kesimpulan

Metode pembanding non-deep learning berupa posisi garis air dari profil kecerahan menggunakan regresi linear telah berhasil dijalankan pada dataset primer berbasis blok.

Metode tersebut menghasilkan MAE 24,913335 mm, RMSE 28,414566 mm, dan R² -0,000081.

Hasil diagnosis menunjukkan bahwa posisi kandidat garis air memiliki korelasi yang sangat rendah terhadap tinggi air. Prediksi model juga hampir konstan pada rentang 49,48–50,90 mm.

Sebagai alternatif, Ridge Regression menggunakan 1.008 fitur piksel grayscale dan profil kecerahan dengan pemilihan parameter melalui GridSearchCV dan GroupKFold pada data train.

Ridge menghasilkan MAE 13,936531 mm, RMSE 19,781331 mm, dan R² 0,515310. Hasil tersebut menunjukkan penurunan MAE sebesar 44,06% dibandingkan metode awal pada dataset dan pemisahan data yang sama.

Kedua metode tetap termasuk pembanding non-deep learning. Seluruh metrik telah diverifikasi ulang berdasarkan file prediksi, menggunakan data hash yang identik, satuan milimeter, dan tanpa evaluasi data test.

Metode awal tetap dipertahankan sesuai ketentuan Issue #8, sedangkan Ridge Regression disediakan sebagai pembanding alternatif berdasarkan dukungan hasil empiris.

Penetapan pembanding resmi, penyelarasan protokol berbasis blok, dan pencatatan hasil pada Papan Tim perlu dituntaskan sebelum Issue #8 dinyatakan selesai.

---

**Status eksperimen: BERHASIL DAN TERVERIFIKASI**

**Status Issue #8: Menunggu penyelesaian integrasi, dokumentasi Papan Tim, dan review pembimbing.**