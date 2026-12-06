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
