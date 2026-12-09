# Ringkasan Eksperimen Sprint 2 — Jalur TL (`123450038`)

- **Model:** Transfer Learning `ResNet-18` (`models/123450038/sprint2_tl.py`)
- **Data hash:** `417c70ad079cdb5a` (`data/cropped_blok_mm/dataset.npz`, Blok 1 train `125`, Blok 2 val `123`, test tidak dievaluasi)
- **Ablation (seed 1):**
  - `T0` (`layer4+fc`, `MSELoss`, normalisasi tunggal ImageNet): `val_mae = 14.5158 mm`, `val_mae_kondisi = 14.3062 mm`
  - `T1` (`layer4+fc`, `SmoothL1Loss(beta=2.0)`): `val_mae = 11.2589 mm`, `val_mae_kondisi = 10.9617 mm` (**terpilih**)
  - `T2` (`layer3+layer4+fc`, `SmoothL1Loss(beta=2.0)`): `val_mae = 11.6172 mm`, `val_mae_kondisi = 11.4409 mm`
- **Hasil 3 seed konfigurasi akhir (`T1`):**
  - `val_mae` frame: `11.061018 ± 0.587448 mm`
  - `val_mae_kondisi`: `10.795943 ± 0.560718 mm`
  - `val_rmse`: `15.800261 ± 0.158646 mm`
  - `val_r2`: `0.690749 ± 0.006192`
