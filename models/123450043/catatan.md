
# Catatan Model RNN - Enggli Rahmadhani

## Arsitektur Model
Menggunakan GRU (Gated Recurrent Unit) untuk memproses citra wadah berukuran 224x224 sebagai urutan 224 timestep.

Setiap timestep merepresentasikan satu baris citra dengan 672 fitur (224 x 3 kanal RGB).

Hidden size: 48
Output: 1 nilai kontinu (tinggi air dalam mm).

## Alasan Optimizer
Menggunakan AdamW dengan learning rate 0.001 dan weight decay 0.0001 karena optimizer ini menggunakan adaptasi learning rate serta regularisasi bobot.

## Regularisasi
- Dropout: 0.1
- Weight decay: 0.0001
- Gradient clipping: 1.0

## Pengaturan Training
- Batch size: 16
- Epoch: 5
- Loss function: Mean Squared Error (MSE)
- Seed: 1

## Pengujian Data Simulasi
Program berhasil dijalankan sampai akhir menggunakan data simulasi.

RMSE: 121.133204
MAE: 109.660160
R2: -4.541463
Durasi: 9.2 detik

Catatan: Hasil ini hanya untuk menguji alur program dan bukan hasil eksperimen data primer.

## Pencarian Hyperparameter
Belum dilakukan. Pengaturan saat ini merupakan konfigurasi awal untuk smoke test.

## Ablation
Belum dilakukan. Direncanakan pada tahap eksperimen berikutnya.

## Hasil 3 Seed
Belum dilakukan. Menunggu data primer dan konfigurasi akhir.

## Eksperimen Data Primer Berbasis Blok - Issue #18

Implementasi terbaru menggunakan run_blok.py dengan
dataset acuan hasil penyelesaian Issue #5.

Konfigurasi aktual:

- Arsitektur: Bidirectional GRU
- Input: RGB 224 x 224
- Average pooling: 4 x 4
- Timestep: 56
- Fitur per timestep: 168
- Hidden size: 64
- Dropout: 0.2
- Optimizer: Adam
- Learning rate: 0.001
- Loss: SmoothL1Loss
- Epoch: 30
- Batch size: 16
- Seed: 1
- Pemilihan hasil: MAE validasi terendah
- Normalisasi: statistik data training
- Satuan prediksi: mm

Dataset:

- Data hash: 417c70ad079cdb5a
- Train: 125 frame
- Validation: 123 frame
- Test dievaluasi: 0 frame

Hasil validasi:

- MAE: 10.963981 mm
- RMSE: 15.235911 mm
- R2: 0.712466
- Durasi: 25.3 detik
- Penurunan MAE terhadap baseline: 55.99%

Hasil penghitungan ulang dari pred_val.npy
sesuai dengan seluruh nilai pada metrics.json.

Artefak eksperimen primer berbasis blok berada
di results/123450043/blok_mm/.

Konfigurasi dan hasil yang ditulis pada bagian
sebelumnya merupakan catatan eksperimen historis.

Bukti pemeriksaan:
reports/issue18_validasi_rnn.md

## Sprint 2 â€” Tugas #21

Data hash: `417c70ad079cdb5a`. Evaluasi validation saja. Checkpoint dipilih berdasarkan MAE frame seperti Sprint 1; varian augmentasi dipilih berdasarkan MAE kondisi.

| Varian | Seed | MAE frame (mm) | MAE kondisi (mm) | Durasi (s) |
|---|---:|---:|---:|---:|
| S0 | 1 | 10.963982 | 10.804097 | 23.627 |
| S1 | 1 | 13.194710 | 13.174173 | 21.559 |

M0/M1 menggunakan prediksi S0 seed 1 yang sama: 10.963982 vs 10.804097 mm. Agregasi kondisi menyamakan bobot kondisi.

Varian terpilih S0 berdasarkan MAE kondisi validation terendah.

| Varian akhir | Seed | MAE frame (mm) | MAE kondisi (mm) | Durasi (s) |
|---|---:|---:|---:|---:|
| S0 | 1 | 10.963982 | 10.804097 | 23.627 |
| S0 | 2 | 12.387592 | 12.092421 | 20.079 |
| S0 | 3 | 11.965050 | 11.580631 | 18.570 |

val_mae: 11.772208 Â± 0.731135 mm (SD sampel).

val_mae_kondisi: 11.492383 Â± 0.648680 mm (SD sampel).


### Kesimpulan Sprint 2

- M0/M1: agregasi per kondisi memberikan bobot evaluasi yang sama untuk setiap kondisi.
- S0/S1: augmentasi horizontal dan kecerahan meningkatkan MAE kondisi sebesar 21,94% pada seed 1, sehingga konfigurasi tanpa augmentasi dipertahankan.
- Konfigurasi S0 menghasilkan MAE frame 11,772208 ± 0,731135 mm dan MAE kondisi 11,492383 ± 0,648680 mm.
- Pemilihan checkpoint menggunakan MAE frame, sedangkan pemilihan varian menggunakan MAE kondisi validation.
- Dataset primer Sprint 1 dipertahankan tanpa pengambilan data ulang.
- Data test tidak dievaluasi.
- Hasil augmentasi hanya berlaku untuk konfigurasi dan dataset yang diuji.

## Sprint 2 - Tugas #23

Data hash: `417c70ad079cdb5a`. Validation only; test tidak dievaluasi.
N0: posisi kontras maksimum + regresi linear. N1: profil kecerahan 224 baris + Random Forest (100 pohon).

| Varian | Seed | MAE frame (mm) | MAE kondisi (mm) | RMSE (mm) | R2 |
|---|---:|---:|---:|---:|---:|
| N0 | 1 | 25.009307 | 24.817038 | 28.453993 | -0.002858 |
| N1 | 1 | 20.774065 | 20.524080 | 27.520889 | 0.061838 |

Konfigurasi terpilih: N1, berdasarkan MAE kondisi validation terendah.

| Varian akhir | Seed | MAE frame (mm) | MAE kondisi (mm) | RMSE (mm) | R2 |
|---|---:|---:|---:|---:|---:|
| N1 | 1 | 20.774065 | 20.524080 | 27.520889 | 0.061838 |
| N1 | 2 | 21.395854 | 21.080680 | 28.013418 | 0.027958 |
| N1 | 3 | 21.546179 | 21.274660 | 28.323354 | 0.006330 |

val_mae: 21.238699 +/- 0.409345 mm (SD sampel).

val_mae_kondisi: 20.959807 +/- 0.389616 mm (SD sampel).

N0 dapat keliru memilih tepi kertas skala atau wadah bening, bukan permukaan air. Perbandingan N0/N1 mengubah fitur sekaligus estimator, sehingga tidak mengisolasi kontribusi masing-masing. N0 deterministik; bila terpilih, seed tidak mengubah hasil.


### Analisis dan Kesimpulan Non-DL

- N0 menghasilkan MAE kondisi 24.817038 mm dan R2 negatif, sehingga metode garis kontras maksimum belum mampu menaksir tinggi air secara memadai.
- Salah satu kemungkinan penyebabnya adalah kontras tepi wadah bening dan kertas skala yang lebih kuat daripada garis permukaan air.
- N1 menurunkan MAE kondisi sebesar 17.30% pada seed 1 dibandingkan N0.
- N1 dipilih sebagai konfigurasi akhir berdasarkan MAE kondisi validation.
- Hasil tiga seed N1 adalah MAE frame 21.238699 +/- 0.409345 mm dan MAE kondisi 20.959807 +/- 0.389616 mm.
- BiGRU menurunkan MAE kondisi sebesar 45.17% dibandingkan pembanding non-DL.
- Perbandingan N0/N1 mengubah fitur sekaligus estimator sehingga pengaruh masing-masing komponen tidak dapat dipisahkan.
- Data test tidak dievaluasi.
- Data hash sesuai MANIFEST tim.

