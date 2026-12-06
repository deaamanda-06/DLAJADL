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
