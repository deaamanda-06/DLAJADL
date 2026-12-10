# Visionary Bytes (Tim 02) — Taksiran Tinggi Air di Wadah B dari Citra

Proyek Capstone Deep Learning (*Satu Kasus, Empat Keluarga Model*), Program Studi Sains Data ITERA — Data Science Workbench.

- **Kasus:** Regresi tinggi permukaan air di dalam wadah B (`0.0–98.0 mm`) dari citra kamera meja berukuran `224×224` RGB setelah pompa berhenti.
- **Data primer:** Sesi meja uji 5V (`tim02_sesi-20261116-095756.tar.gz`, 75 kondisi / 3 blok × 25 langkah, 4.005 frame sumber → 373 frame air diam).
- **Temuan utama Sprint 2:** Jalur **Transfer Learning (`tl` ResNet-18 `T1`)** meraih akurasi tertinggi (`val_mae_kondisi = 10.7959 ± 0.5607 mm`), sedangkan **RNN BiGRU (`rnn` `S0`)** meraih `val_mae_kondisi = 11.4924 ± 0.6487 mm` (turun **45.17%** dibanding pembanding non-DL `N1`) dengan ukuran ONNX hanya **355.35 KB** dan latensi CPU **0.694 ms/bingkai**, sehingga dipilih sebagai purwarupa B-min.

---

## Anggota Tim & Pembagian Jalur

| Anggota | NIM | Jalur Model | Tugas Sampingan |
|---|---|---|---|
| Dea Amanda | `123450006` | CNN dari nol (`models/123450006/sprint2_cnn.py`) | Koordinator Tim |
| Hanna Gresia Sinaga | `123450038` | Transfer Learning ResNet-18 (`models/123450038/sprint2_tl.py`) | Reproduksi, Demo, & Purwarupa |
| Enggli Rahmadhani | `123450043` | RNN BiGRU & Non-DL (`models/123450043/sprint2_gru.py`) | Analis Utama |
| Benget Sidabutar | `123450047` | Transformer Encoder (`models/123450047/run_sprint2.py`) | Penjaga Data & Evaluasi |

---

## Cara Mendapatkan Data & Menjalankan Ulang dari Nol

1. **Siapkan lingkungan Python** (disarankan Python 3.12+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Unduh dan ekstrak data primer sesi meja** dari tautan pada kartu *Kasus tim* di DSWorkbench (`tim02_sesi-20261116-095756.tar.gz`, detail integritas dan SHA256 tercatat di `data/MANIFEST.json` dan `data/CATATAN-SESI.md`):
   ```bash
   tar -xzf tim02_sesi-20261116-095756.tar.gz -C data
   ```
3. **Jalankan pemotong ROI Wadah B** (`1280×720` → ROI `(820, 300, 1140, 720)` → `224×224`, target `mm`, split berbasis blok: Blok 1 train `125`, Blok 2 val `123`, Blok 3 test `125`):
   ```bash
   python -m src.protokol.pemotong_blok
   ```
4. **Jalankan eksperimen jalur Sprint 2** (masing-masing melakukan ablation 1 seed dan evaluasi 3 seed pada konfigurasi terpilih, tanpa menyentuh Blok 3 uji):
   ```bash
   python models/123450006/sprint2_cnn.py
   python models/123450038/sprint2_tl.py
   python models/123450043/sprint2_gru.py
   python models/123450043/sprint2_nondl.py
   python models/123450047/run_sprint2.py
   ```
   *(Untuk alur terpadu Sprint 1 berbasis split kondisi `seed 2026`, dapat dijalankan lewat `python -m src.protokol.pemotong` lalu `python run_all.py --seeds 1`.)*
5. **Jalankan inferensi Purwarupa B-min (ONNX CPU):**
   ```bash
   # Opsional jika ingin mengekspor ulang ONNX dari awal: python ekspor_onnx.py
   python inferensi.py --ambang 70.0
   ```

---

## Ringkasan Hasil Komparasi (Validasi Blok 2, $n_{\text{val}} = 123$, Seed 1–3)

| Jalur / Model | NIM | Varian Terpilih | `val_mae` frame (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Ukuran / Latensi CPU |
|---|---|---|---:|---:|---:|---:|---|
| Penebak Tetap (`N0`) | `baseline` | Mean predictor (1 seed) | `25.0093` | `24.8170` | `28.4540` | `-0.0029` | — / `< 0.1 ms` |
| Non-DL (`N1`) | `123450043` | Profil intensitas + RF | `21.2387 ± 0.4093` | `20.9598 ± 0.3896` | `27.9526 ± 0.4047` | `0.0320 ± 0.0280` | ~1.2 MB / `< 1 ms` |
| Transformer (`trf`) | `123450047` | Patch ViT Encoder (1 seed) | `12.8183` | — | `18.3445` | `0.5832` | ~1.1 MB / — |
| CNN (`cnn`) | `123450006` | `S1_aug_wd` | `12.6168 ± 0.4090` | `12.4020 ± 0.4457` | `17.4719 ± 0.3925` | `0.6217 ± 0.0169` | ~1.6 MB / ~4.2 ms |
| **RNN BiGRU (`rnn`)** | `123450043` | `S0` (**Purwarupa B-min**) | `11.7722 ± 0.7311` | `11.4924 ± 0.6487` | `16.9049 ± 1.6905` | `0.6437 ± 0.0710` | **`355.35 KB` / `0.694 ms`** |
| Transfer Learning (`tl`) | `123450038` | `T1` (`ResNet-18`, `SmoothL1`) | **`11.0610 ± 0.5874`** | **`10.7959 ± 0.5607`** | **`15.8003 ± 0.1586`** | **`0.6907 ± 0.0062`** | ~42.7 MB / ~18.5 ms |

*Catatan: Data uji (Blok 3) belum dievaluasi pada Sprint 2 dan hanya akan dievaluasi sekali (`--final`) oleh Penjaga Data pada tahap akhir.*

---

## Purwarupa B-min: Jalur Terpilih & Contoh Inferensi

- **Jalur terpilih:** **RNN BiGRU (`models/123450043/`, varian `S0`)** → diekspor ke `results/purwarupa/model_terpilih.onnx` (`ekspor_onnx.py`, `inferensi.py`).
- **Alasan pemilihan (akurasi + latensi/ukuran):** BiGRU `S0` mencapai `val_mae_kondisi = 11.4924 ± 0.6487 mm` (hanya terpaut `~0.70 mm` dari `tl` ResNet-18 dan turun `45.17%` dibanding non-DL `N1`), namun berkas ONNX-nya hanya **355.35 KB** (~120× lebih kecil dari ResNet-18) dengan latensi **0.694 ms** per bingkai ROI `224×224` di CPU (`CPUExecutionProvider`), jauh di bawah interval kamera meja (`500 ms`).

**5 Contoh Inferensi Data Validasi (Blok 2 — bukan data uji):**

| Kondisi | Berkas Frame | Label Asli (mm) | Prediksi ONNX (mm) | Galat Absolut (mm) | Status Pompa (B-penuh, $\ge 70$ mm) |
|---:|---|---:|---:|---:|---|
| 27 | `f001514.jpg` | 0.0 | 27.06 | 27.06 | `POMPA SIAP/NYALA` |
| 50 | `f002716.jpg` | 25.0 | 21.39 | 3.61 | `POMPA SIAP/NYALA` |
| 47 | `f002543.jpg` | 41.0 | 56.94 | 15.94 | `POMPA SIAP/NYALA` |
| 39 | `f002139.jpg` | 70.0 | 73.67 | 3.67 | `MATIKAN POMPA` |
| 49 | `f002640.jpg` | 98.0 | 73.52 | 24.48 | `MATIKAN POMPA` |

---

## Struktur Repositori

```text
src/common/         modul starter evaluasi, split beku, manifest, dan baseline
src/protokol/       pemotong ROI & pemuat data protokol tim (PROTOKOL.md)
data/               MANIFEST.json & CATATAN-SESI.md (berkas data mentah di-.gitignore)
models/<nim>/       kode model, skrip Sprint 2, dan catatan eksperimen tiap anggota
results/<nim>/      berkas hasil (metrics.json, pred_val.npy, summary.json)
results/purwarupa/  model ONNX terpilih untuk inferensi (model_terpilih.onnx)
reports/tim.md      laporan komparasi lengkap tim (6 bagian)
AI_LOG.md           catatan pemakaian AI seluruh anggota
ekspor_onnx.py      skrip ekspor model terpilih ke ONNX
inferensi.py        skrip inferensi ringan ONNX Runtime CPU (+ ambang pompa)
run_all.py          skrip reproduksi & pembangkit tabel komparasi
```

Lisensi: MIT.
