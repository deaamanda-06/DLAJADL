# Catatan Model Transfer Learning (123450038 — Hanna Gresia Sinaga)

## Arsitektur & Konfigurasi
- **Backbone:** `ResNet-18` pralatih (`ResNet18_Weights.DEFAULT`, torchvision)
- **Kepala Regresi:** `Dropout(0.2)` → `Linear(512, 1)` → aktivasi `softplus` (menjamin taksiran tinggi air $\ge 0$ mm)
- **Input:** citra ROI Wadah B `224×224` RGB (`[0, 1]`), dinormalisasi dengan statistik ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

## Alasan Optimizer
Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-4`) karena adaptasi learning rate per parameter mempercepat konvergensi saat fine-tuning layer akhir ResNet-18 pada jumlah sampel kecil (125 citra latih), sementara *decoupled weight decay* menahan overfitting bobot tanpa mengganggu dinamika gradien adaptif.

## Regularisasi
1. **Pembekuan layer awal (*freezing*):** `conv1`, `bn1`, `layer1`, `layer2`, dan `layer3` dibekukan pada konfigurasi terpilih (`T1`) agar fitur visual dasar tidak rusak oleh dataset kecil.
2. **Dropout (`0.2`)** sebelum layer linear akhir.
3. **Weight decay (`1e-4`)** pada `AdamW`.
4. **Early checkpoint selection:** memilih bobot epoch dengan `val_mae` terendah selama 20 epoch.

## Penyempurnaan dari Temuan Sprint 1
Pada Sprint 1 (`models/123450038/run.py`), ditemukan dua kelemahan utama:
1. **Normalisasi ganda:** `src/protokol/data.py` menstandarkan citra dengan statistik train, lalu `run.py` menormalisasi ulang dengan statistik ImageNet sehingga distribusi input bergeser dari ekspektasi bobot pralatih. Di `models/123450038/sprint2_tl.py`, input diambil langsung dalam skala `[0, 1]` dari `data/cropped_blok_mm/dataset.npz` lalu dinormalisasi satu kali dengan statistik ImageNet.
2. **Ketidakcocokan fungsi loss & pelatihan singkat:** Sprint 1 memakai `MSELoss` dan 6 epoch, padahal metrik utama adalah **MAE (mm)**. Di Sprint 2 epoch dinaikkan menjadi 20 dan diuji penyelarasan loss ke `SmoothL1Loss(beta=2.0)` serta *unfreezing* `layer3`.

---

## Sprint 2 — Ablation ($\ge 2$ Variasi, Seed 1)

Dataset acuan Sprint 2: `data/cropped_blok_mm/dataset.npz` (`data_hash: 417c70ad079cdb5a`, target dalam **mm**, Blok 1 train `125` frame / 25 kondisi, Blok 2 val `123` frame / 25 kondisi). Data uji (Blok 3) **tidak dievaluasi**.

| Varian | Perubahan Komponen | Seed | `val_mae` frame (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `T0` | Baseline TL (`layer4+fc`, `MSELoss`, normalisasi tunggal ImageNet) | 1 | 14.515764 | 14.306209 | 19.052838 | 0.550352 | 270.4 |
| `T1` | **Ablation 1 (Loss):** ganti `MSELoss` → `SmoothL1Loss(beta=2.0)` | 1 | **11.258918** | **10.961715** | **15.903851** | **0.686702** | 218.5 |
| `T2` | **Ablation 2 (Unfreeze):** `SmoothL1Loss` + unfreeze `layer3` (`lr=5e-4`) | 1 | 11.617191 | 11.440853 | 17.158836 | 0.635306 | 244.0 |

**Analisis Ablation:**
- **`T0` → `T1` (Loss alignment):** Mengganti `MSELoss` dengan `SmoothL1Loss(beta=2.0)` menurunkan `val_mae_kondisi` sebesar **23.38%** (dari `14.3062 mm` menjadi `10.9617 mm`) dan menaikkan $R^2$ dari `0.5504` ke `0.6867`. Hal ini karena `SmoothL1Loss` mengoptimalkan gradien linear seperti MAE pada galat besar sehingga tidak terlalu ditarik oleh beberapa kondisi ekstrem.
- **`T1` → `T2` (Gradual unfreeze):** Membuka `layer3` justru menaikkan `val_mae_kondisi` sebesar **4.37%** (`10.9617 mm` → `11.4409 mm`), menunjukkan bahwa menambah jumlah parameter terlatih pada dataset kecil (125 citra latih / 25 kondisi) mulai memicu *overfitting*.
- **Konfigurasi terpilih:** **`T1`** berdasarkan `val_mae_kondisi` terendah.

---

## Hasil 3 Seed Konfigurasi Akhir (`T1`)

| Varian | Seed | `val_mae` frame (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi (s) |
|---|---:|---:|---:|---:|---:|---:|
| `T1` | 1 | 11.258918 | 10.961715 | 15.903851 | 0.686702 | 218.5 |
| `T1` | 2 | 10.400177 | 10.171029 | 15.879310 | 0.687668 | 294.9 |
| `T1` | 3 | 11.523960 | 11.255084 | 15.617621 | 0.697876 | 370.0 |
| **Rata-rata ± SD** | **1–3** | **11.0610 ± 0.5874** | **10.7959 ± 0.5607** | **15.8003 ± 0.1586** | **0.6907 ± 0.0062** | — |

### Perbandingan terhadap Pembanding Non-DL Tim (`N1`)
- Pembanding non-DL terbaik tim (`results/baseline_nondl_sprint2/`, Random Forest atas profil kecerahan 224 baris, 3 seed):
  - `val_mae` frame: `21.2387 ± 0.4093 mm`
  - `val_mae_kondisi`: `20.9598 ± 0.3896 mm`
- Jalur TL (`T1`) menurunkan `val_mae_kondisi` sebesar **48.49%** dibandingkan pembanding non-DL `N1` (`10.7959 mm` vs `20.9598 mm`).

## Batas Data & Kendala yang Diamati
- **Ukuran dataset latih terbatas:** Blok 1 hanya berisi `25` kondisi (`125` frame) dengan rentang label `0.0–84.0 mm`, sedangkan Blok 2 (validasi) mencapai `98.0 mm`, sehingga rentang atas (`85–98 mm`) menuntut ekstrapolasi.
- **Artefak visual wadah:** Pantulan lampu pada dinding botol plastik transparan dan penggaris kertas yang sedikit melengkung membatasi presisi pembacaan di bawah ~10 mm tanpa segmentasi garis air yang lebih tajam.
- **Evaluasi data uji:** Sesuai protokol Sprint 2, data uji (Blok 3) tidak dievaluasi pada tahap ini.
