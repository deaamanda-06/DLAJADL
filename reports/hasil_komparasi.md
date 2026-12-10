# Hasil Komparasi Sprint 2 — Tim 02 (Ruang Cerdas 5 Volt)

- **Dataset acuan:** `data/cropped_blok_mm/dataset.npz` (`data_hash: 417c70ad079cdb5a`, `n_val = 123` bingkai / `25` kondisi, `n_test = 0`, satuan `mm`)
- **Seed evaluasi:** `[1, 2, 3]` (`rerata ± sb`, simpangan baku sampel $n-1$)
- **Status pemeriksaan artefak:** Seluruh `metrics.json` dan `pred_val.npy` lolos validasi skema, batas nilai, isolasi uji, dan kesamaan `data_hash`.

## 1. Rekapitulasi Komparasi Antarjalur (Rerata ± SB, 3 Seed)

| NIM | Jalur / Model | Varian | `val_mae` bingkai (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi rerata (s) | Perangkat |
|---|---|---|---|---|---|---|---|---|
| baseline | Penebak tetap (`N0`) | Mean latih (1 seed) | 24.9133 | 24.8170 | 28.4146 | -0.0001 | 0.8 | cpu laptop |
| baseline | Ridge blok | Piksel 2D (1 seed) | 13.9365 | — | 19.7813 | 0.5153 | 3.2 | cpu laptop |
| 123450043 | Non-DL (`N1`) | Profil + RF (3 seed) | 21.2387 ± 0.4093 | 20.9598 ± 0.3896 | 27.9526 ± 0.4047 | 0.0320 ± 0.0280 | 0.72 | cpu laptop |
| 123450006 | cnn | S1_aug_wd | 12.6168 ± 0.4090 | 12.4020 ± 0.4457 | 17.4719 ± 0.3925 | 0.6217 ± 0.0169 | 580.7 | cpu laptop |
| 123450038 | tl | T1 (ResNet-18) | 11.0610 ± 0.5874 | 10.7959 ± 0.5607 | 15.8003 ± 0.1586 | 0.6907 ± 0.0062 | 294.5 | cpu laptop |
| 123450043 | rnn | S0 (BiGRU) | 11.7722 ± 0.7311 | 11.4924 ± 0.6487 | 16.9049 ± 1.6905 | 0.6437 ± 0.0710 | 20.8 | cpu laptop |
| 123450047 | trf | S0 (ViT Patch) | 13.4988 ± 2.8845 | 13.3598 ± 2.8664 | 18.6249 ± 4.5876 | 0.5529 ± 0.2146 | 86.2 | cpu laptop |

## 2. Rincian Evaluasi Per Seed (Blok 2 Validasi, `n_val = 123`)

| NIM | Model | Seed | `val_mae` (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi (s) | `data_hash` |
|---|---|---|---|---|---|---|---|---|
| 123450043 | nondl_rf | 1 | 20.7741 | 20.5241 | 27.5209 | 0.0618 | 0.69 | `417c70ad079cdb5a` |
| 123450043 | nondl_rf | 2 | 21.3959 | 21.0807 | 28.0134 | 0.0280 | 0.72 | `417c70ad079cdb5a` |
| 123450043 | nondl_rf | 3 | 21.5462 | 21.2747 | 28.3234 | 0.0063 | 0.74 | `417c70ad079cdb5a` |
| 123450006 | cnn | 1 | 12.5701 | 12.3042 | 17.0547 | 0.6397 | 562.3 | `417c70ad079cdb5a` |
| 123450006 | cnn | 2 | 13.0472 | 12.8884 | 17.5273 | 0.6195 | 554.6 | `417c70ad079cdb5a` |
| 123450006 | cnn | 3 | 12.2331 | 12.0133 | 17.8338 | 0.6061 | 625.2 | `417c70ad079cdb5a` |
| 123450038 | tl | 1 | 11.2589 | 10.9617 | 15.9039 | 0.6867 | 218.5 | `417c70ad079cdb5a` |
| 123450038 | tl | 2 | 10.4002 | 10.1710 | 15.8793 | 0.6877 | 294.9 | `417c70ad079cdb5a` |
| 123450038 | tl | 3 | 11.5240 | 11.2551 | 15.6176 | 0.6979 | 370.0 | `417c70ad079cdb5a` |
| 123450043 | rnn | 1 | 10.9640 | 10.8041 | 15.2359 | 0.7125 | 23.6 | `417c70ad079cdb5a` |
| 123450043 | rnn | 2 | 12.3876 | 12.0924 | 18.6162 | 0.5707 | 20.1 | `417c70ad079cdb5a` |
| 123450043 | rnn | 3 | 11.9650 | 11.5806 | 16.8625 | 0.6478 | 18.6 | `417c70ad079cdb5a` |
| 123450047 | trf | 1 | 12.8183 | 12.5997 | 18.3445 | 0.5832 | 100.3 | `417c70ad079cdb5a` |
| 123450047 | trf | 2 | 16.6627 | 16.5297 | 23.3463 | 0.3249 | 78.7 | `417c70ad079cdb5a` |
| 123450047 | trf | 3 | 11.0154 | 10.9501 | 14.1839 | 0.7508 | 79.5 | `417c70ad079cdb5a` |
