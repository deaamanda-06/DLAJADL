# Komparasi GRU dan Non-DL Sprint 2

Analis Utama: Enggli Rahmadhani (123450043)

Data hash: 417c70ad079cdb5a
Evaluasi: validation, 123 frame dan 25 kondisi.
Seed: 1, 2, 3.

| Model | MAE frame mean | SD frame | MAE kondisi mean | SD kondisi |
|---|---:|---:|---:|---:|
| Non-DL Random Forest | 21.238699 | 0.409345 | 20.959807 | 0.389616 |
| Bidirectional GRU | 11.772208 | 0.731135 | 11.492383 | 0.648680 |

Seluruh metrik MAE menggunakan satuan mm.

BiGRU memberikan penurunan MAE kondisi sebesar 45.17% dibandingkan Random Forest pada data validation.

Pembanding non-DL menjadi acuan kinerja dasar dalam komparasi tim.

Data test tidak dievaluasi dan konfigurasi dipilih berdasarkan validation.
