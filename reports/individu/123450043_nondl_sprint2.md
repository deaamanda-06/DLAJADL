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

