## Ringkasan Eksperimen Sprint 2 â€” Jalur CNN (123450006)

- **Data hash:** `7a686d122351ef52` (validasi blok, tanpa `--final`)
- **Varian terpilih:** `S1_aug_wd` (`augmentasi_dan_wd=True`)

### 1. Perbandingan Ablation (Seed 1)
| Varian | Deskripsi | MAE per bingkai / M0 (mm) | MAE per kondisi / M1 (mm) | RMSE (mm) | R2 | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|
| S0 | Tanpa augmentasi, weight_decay=1e-4 | 13.9805 | 13.6972 | 19.0816 | 0.5490 | 405.8 |
| S1 | Geser horizontal <=12% + jitter kecerahan + weight_decay=1e-3 | 12.5701 | 12.3042 | 17.0547 | 0.6397 | 562.3 |

### 2. Evaluasi 3 Seed Konfigurasi Akhir (`S1_aug_wd`)
| Seed | MAE per bingkai / M0 (mm) | MAE per kondisi / M1 (mm) | RMSE (mm) | R2 | Durasi (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.5701 | 12.3042 | 17.0547 | 0.6397 | 562.3 |
| 2 | 13.0472 | 12.8884 | 17.5273 | 0.6195 | 554.6 |
| 3 | 12.2331 | 12.0133 | 17.8338 | 0.6061 | 625.2 |

- **MAE per bingkai (M0) (3 seed):** 12.6168 Â± 0.4090
- **MAE per kondisi (M1) (3 seed):** 12.4020 Â± 0.4457
- **RMSE validasi (3 seed):** 17.4719 Â± 0.3925
- **R2 validasi (3 seed):** 0.6217 Â± 0.0169

