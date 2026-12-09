# Catatan Jalur CNN — Dea Amanda (123450006)

## Sprint 2: Penyempurnaan, Ablation, dan Evaluasi 3 Seed
- **Data acuan:** `data/cropped_blok_mm/dataset.npz` (`data_hash`: `7a686d122351ef52`, satuan target `mm`, pemisahan per blok, normalisasi statistik kanal hanya dari data latih).
- **Skrip eksperimen:** `models/123450006/sprint2_cnn.py` dan `models/123450006/run.py`.

### 1. Tabel Perbandingan Varian & Ablation (Seed 1)
| Varian | Konfigurasi | MAE per bingkai / M0 (mm) | MAE per kondisi / M1 (mm) | RMSE (mm) | R2 | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|
| `S0_baseline` | CNN 4-blok tanpa augmentasi, `AdamW(lr=1e-3, wd=1e-4)`, `dropout=0.20` | 13.9805 | 13.6972 | 19.0816 | 0.5490 | 405.8 |
| `S1_aug_wd` | CNN 4-blok + geser horizontal acak $\le 12\%$ lebar ROI + jitter kecerahan $[0.92, 1.08]$ + `AdamW(lr=1e-3, wd=1e-3)`, `dropout=0.25` | **12.5701** | **12.3042** | **17.0547** | **0.6397** | 562.3 |

### 2. Hasil Konfigurasi Akhir (`S1_aug_wd`) pada 3 Seed
| Seed | MAE per bingkai / M0 (mm) | MAE per kondisi / M1 (mm) | RMSE (mm) | R2 | Durasi (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.5701 | 12.3042 | 17.0547 | 0.6397 | 562.3 |
| 2 | 13.0472 | 12.8884 | 17.5273 | 0.6195 | 554.6 |
| 3 | 12.2331 | 12.0133 | 17.8338 | 0.6061 | 625.2 |
| **Rerata ± SD** | **12.6168 ± 0.4090** | **12.4020 ± 0.4457** | **17.4719 ± 0.3925** | **0.6217 ± 0.0169** | **580.7 ± 38.7** |

**Kesimpulan:** Penambahan augmentasi geser horizontal ($\le 12\%$), jitter kecerahan, dan regularisasi *weight decay* `1e-3` (`S1`) menurunkan MAE per kondisi (`M1`) sebesar `1.3930 mm` dibanding baseline (`S0`) dengan capaian rata-rata 3 seed `12.4020 ± 0.4457 mm` (serta `12.6168 ± 0.4090 mm` untuk MAE per bingkai `M0`).
