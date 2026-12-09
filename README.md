# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Perintah Reproduksi Demo Sprint 1 (Tim 02 — Ruang Cerdas 5 Volt)

Alur lengkap dari data meja uji → pemotong ROI → baseline & setiap jalur model → tabel komparasi:

```bash
# 1. Ekstrak arsip sesi meja uji ke folder data/ (jika belum diekstrak)
tar -xzf tim02_sesi-20261116-095756.tar.gz -C data

# 2. Jalankan pemotong ROI Wadah B (1280x720 -> 224x224 RGB)
python -m src.protokol.pemotong

# 3. Jalankan baseline + seluruh jalur model (CNN, TL, RNN, Transformer) & rakit tabel komparasi
python run_all.py --seeds 1
```

Hasil tabel komparasi otomatis tersimpan di `reports/hasil_komparasi.md` dan setiap metrik di `results/<nim>/metrics.json`.
Untuk menjalankan hanya satu jalur tertentu (misal seed 1, 2, 3):

```bash
python run_all.py --seeds 1 2 3 --hanya 123450006 123450038 123450043 123450047
```

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.

## Cara Reproduksi Alur Sprint 1

Pastikan seluruh dependensi terpasang di environment Python Anda:

```bash
pip install -r requirements.txt

```

Untuk menjalankan keseluruhan alur (muat data -> baseline -> evaluasi setiap jalur model -> pembuatan tabel komparasi), jalankan perintah berikut dari direktori utama repositori:

```bash
python run_all.py
```

Setelah proses selesai, hasil metrik masing-masing jalur akan tersimpan di folder `results/<nim>/metrics.json` dan tabel komparasi akhir dapat dilihat pada `reports/hasil_komparasi.md`.

## Purwarupa B-min: Jalur Terpilih & Contoh Inferensi (Sprint 2)

- **Jalur terpilih:** **RNN BiGRU (`models/123450043/`, varian `S0`)** → diekspor ke `results/purwarupa/model_terpilih.onnx` (`ekspor_onnx.py`, `inferensi.py`).
- **Alasan pemilihan (akurasi + latensi/ukuran):**
  - **Akurasi:** Pada data acuan Sprint 2 (`data/cropped_blok_mm/dataset.npz`, `data_hash: 417c70ad079cdb5a`), BiGRU `S0` mencapai `val_mae = 11.7722 ± 0.7311 mm` (`val_mae_kondisi = 11.4924 ± 0.6487 mm`) dari 3 seed — turun **45.17%** dibanding pembanding non-DL `N1` (`20.9598 ± 0.3896 mm`), dan hanya terpaut `~0.70 mm` dari jalur TL ResNet-18 (`10.7959 ± 0.5607 mm`).
  - **Ukuran & Latensi CPU:** Berkas ONNX BiGRU hanya **355.35 KB** (jauh lebih ringkas daripada ResNet-18 yang ~42–43 MB) dengan latensi inferensi CPU **0.694 ms** per bingkai ROI `224×224` (ONNX Runtime `CPUExecutionProvider`), sangat aman untuk anggaran waktu meja (`500 ms`/frame).

```bash
# Jalankan inferensi purwarupa pada data validasi (termasuk opsi B-penuh ambang pompa 70 mm)
python inferensi.py --ambang 70.0
```

**5 Contoh Inferensi Data Validasi (Blok 2 — bukan data uji):**

| Kondisi | Berkas Frame | Label Asli (mm) | Prediksi ONNX (mm) | Galat Absolut (mm) | Status Pompa (B-penuh, $\ge 70$ mm) |
|---:|---|---:|---:|---:|---|
| 27 | `f001514.jpg` | 0.0 | 27.06 | 27.06 | `POMPA SIAP/NYALA` |
| 50 | `f002716.jpg` | 25.0 | 21.39 | 3.61 | `POMPA SIAP/NYALA` |
| 47 | `f002543.jpg` | 41.0 | 56.94 | 15.94 | `POMPA SIAP/NYALA` |
| 39 | `f002139.jpg` | 70.0 | 73.67 | 3.67 | `MATIKAN POMPA` |
| 49 | `f002640.jpg` | 98.0 | 73.52 | 24.48 | `MATIKAN POMPA` |
