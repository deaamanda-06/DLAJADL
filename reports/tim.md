# Laporan Tim 02 (Ruang Cerdas 5 Volt) — Sprint 2

Dokumen bersama Tim 02 untuk kasus regresi tinggi air wadah B dari citra. Seluruh angka evaluasi validasi ditarik dari berkas `results/*/sprint2/summary.json`, `results/*/metrics.json`, dan `reports/hasil_komparasi.md` tanpa menyentuh blok uji (`--final`).

---

## Ringkasan

- **Kasus:** Estimasi tinggi permukaan air (dalam satuan `mm`) di dalam wadah B dari citra ROI berukuran $224 \times 224$ piksel yang diambil setelah pompa berhenti.
- **Temuan utama Sprint 2:** Dengan penetapan satuan label dalam `mm`, evaluasi metrik MAE per kondisi, serta ablation pada protokol validasi berbasis blok (`data_hash: 417c70ad079cdb5a`), model **RNN BiGRU (`S0`)** mencapai `val_mae_kondisi = 11.4924 ± 0.6487 mm` (terpaut hanya `0.70 mm` dari TL ResNet-18 `10.7959 ± 0.5607 mm`), sekaligus unggul jauh dalam efisiensi ukuran ONNX (`355.35 KB`) dan latensi inferensi CPU (`0.694 ms/bingkai`) untuk purwarupa B-min.

---

## Protokol

1. **Pembagian Data Berbasis Blok (`split` beku):**
   - Data dibagi per blok siklus pengisian guna mencegah kebocoran antarkondisi berdekatan: **Blok 1** sebagai data latih (`0.0–84.0 mm`), **Blok 2** sebagai data validasi (`n_val = 123` bingkai dari `25` kondisi unik, rentang `0.0–98.0 mm`), dan **Blok 3** sebagai blok uji (`n_test = 0` pada seluruh berkas validasi).
   - Data uji (`--final`) **belum dievaluasi** pada Sprint 2.
2. **Pemilihan Bingkai & ROI:**
   - Hanya bingkai setelah pompa berhenti (setelah 1 detik pertama masa transien riak dibuang) yang digunakan, dipotong pada area **ROI wadah B** ($224 \times 224 \times 3$).
3. **Keputusan Satuan Label:**
   - **Satuan label ditetapkan dalam milimeter (`mm`)** berdasarkan verifikasi `MANIFEST.json` dan skala penggaris fisik pada wadah B (`0.0 mm` hingga `98.0 mm`).
4. **Metrik & Anggaran Komputasi:**
   - Metrik utama: **MAE per bingkai (`val_mae`)** dan **MAE per kondisi (`val_mae_kondisi`**, yakni galat absolut terhadap rata-rata prediksi per kondisi pada 25 kondisi validasi), dilengkapi `RMSE` dan $R^2$.
   - Seluruh konfigurasi pemenang pada keempat jalur deep learning serta pembanding non-DL dievaluasi pada **3 seed (`1, 2, 3`)** di CPU laptop (`rerata ± sb`, simpangan baku sampel $n-1$) dengan `data_hash: 417c70ad079cdb5a`.

---

## Hasil

### 1. Tabel Komparasi Antarjalur (Validasi Blok 2, $n_{\text{val}} = 123$, Seed 1–3)

| Jalur / Model | NIM | Varian Terpilih | `val_mae` per bingkai (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi latih rerata (s) | Latensi / Ukuran |
|---|---|---|---|---|---|---|---|---|
| **Penebak Tetap (`N0`)** | `baseline` | Mean predictor (1 seed) | `24.9133` | `24.8170` | `28.4146` | `-0.0001` | `0.8` | `< 0.1 ms` / — |
| **Non-DL (`N1` Profil + RF)** | `123450043` | Profil intensitas + RF | `21.2387 ± 0.4093` | `20.9598 ± 0.3896` | `27.9526 ± 0.4047` | `0.0320 ± 0.0280` | `0.7` | `< 1 ms` / ~1.2 MB |
| **Baseline Ridge Blok** | `baseline` | Ridge piksel (1 seed) | `13.9365` | — | `19.7813` | `0.5153` | `3.2` | `< 1 ms` / — |
| **Transformer (`trf`)** | `123450047` | `S0` (ViT Patch, 3 seed) | `13.4988 ± 2.8845` | `13.3598 ± 2.8664` | `18.6249 ± 4.5876` | `0.5529 ± 0.2146` | `86.2` | ~3.8 ms / ~1.1 MB |
| **CNN (`cnn`)** | `123450006` | `S1_aug_wd` (geser + WD `1e-3`) | `12.6168 ± 0.4090` | `12.4020 ± 0.4457` | `17.4719 ± 0.3925` | `0.6217 ± 0.0169` | `580.7` | ~4.2 ms / ~1.6 MB |
| **RNN BiGRU (`rnn`)** | `123450043` | `S0` (tanpa aug geser) | `11.7722 ± 0.7311` | `11.4924 ± 0.6487` | `16.9049 ± 1.6905` | `0.6437 ± 0.0710` | `20.8` | **`0.694 ms` / `355.35 KB`** |
| **Transfer Learning (`tl`)** | `123450038` | `T1` (ResNet-18 fine-tune) | **`11.0610 ± 0.5874`** | **`10.7959 ± 0.5607`** | **`15.8003 ± 0.1586`** | **`0.6907 ± 0.0062`** | `294.5` | ~18.5 ms / ~42.7 MB |

### 2. Tabel Ringkas Ablation Tiap Jalur (Seed 1, Validasi Blok 2)

| Jalur | Varian Ablation | Deskripsi Perlakuan | `val_mae` (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Keputusan |
|---|---|---|---|---|---|---|---|
| **CNN (`123450006`)** | `S0_baseline` | Tanpa augmentasi geser, WD `1e-4` | `13.9805` | `13.6972` | `19.0816` | `0.5490` | Pembanding |
| **CNN (`123450006`)** | `S1_aug_wd` | Geser horizontal ±12% + jitter + WD `1e-3` | **`12.5701`** | **`12.3042`** | **`17.0547`** | **`0.6397`** | **Dipilih (`-1.39 mm`)** |
| **TL ResNet-18 (`123450038`)** | `T0` | Backbone beku / baseline TL awal | `14.5158` | `14.3062` | `19.0528` | `0.5504` | Pembanding |
| **TL ResNet-18 (`123450038`)** | `T1` | Fine-tuning terarah jadwal pendek | **`11.2589`** | **`10.9617`** | **`15.9039`** | **`0.6867`** | **Dipilih (`-3.34 mm`)** |
| **TL ResNet-18 (`123450038`)** | `T2` | Fine-tuning lebih dalam / epoch lanjut | `11.6172` | `11.4409` | `17.1588` | `0.6353` | Overfit ringan |
| **RNN BiGRU (`123450043`)** | `S0` | Urutan baris citra asli tanpa geser | **`10.9640`** | **`10.8041`** | **`15.2359`** | **`0.7125`** | **Dipilih** |
| **RNN BiGRU (`123450043`)** | `S1` | Dengan augmentasi geser | `13.1947` | `13.1742` | `16.0185` | `0.6822` | Galat naik `+2.37 mm` |
| **Transformer (`123450047`)** | `S0` | Patch ViT tanpa augmentasi geser | **`12.8183`** | **`12.5997`** | **`18.3445`** | **`0.5832`** | **Dipilih** |
| **Transformer (`123450047`)** | `S1` | Patch ViT dengan augmentasi geser | `13.7742` | `13.5669` | `18.3431` | `0.5832` | Galat naik `+0.97 mm` |
| **Non-DL (`123450043`)** | `N0` | Penebak tetap (rata-rata target latih) | `25.0093` | `24.8170` | `28.4540` | `-0.0029` | Pembanding |
| **Non-DL (`123450043`)** | `N1` | Profil intensitas vertikal + Random Forest | **`20.7741`** | **`20.5241`** | **`27.5209`** | **`0.0618`** | **Dipilih (`-4.29 mm`)** |

### 3. Galat Menurut Rentang Tinggi & Batas Berlaku Data

- **Rentang rendah (`0–25 mm`):** Pada kondisi kosong (`0 mm`) di Blok 2, model cenderung memprediksi di atas nol (galat `~24–27 mm`) karena distribusi sampel kondisi `0 mm` di Blok 1 sangat terbatas.
- **Rentang sedang (`26–70 mm`):** Merupakan wilayah operasional utama data latih Blok 1; seluruh model deep learning (`TL`, `BiGRU`, `CNN`, `Transformer`) mencapai galat terendah pada rentang ini (`MAE < 10 mm`).
- **Rentang tinggi (`71–98 mm`):** Tinggi maksimum pada data latih Blok 1 berhenti di `84.0 mm`, sehingga kondisi `98.0 mm` di Blok 2 berada di luar rentang latih (*ekstrapolasi*) dan menyumbang galat terbesar (`~24–27 mm`).

---

## Analisis

### Fakta Eksperimen
1. Seluruh model deep learning (`TL ResNet-18`, `BiGRU`, `CNN`, `Transformer`) dan `Ridge` menurunkan `val_mae` secara konsisten di bawah penebak tetap `N0` (`24.9133 mm`) maupun non-DL `N1` (`21.2387 mm`).
2. `MAE per kondisi` selalu lebih rendah `0.14–0.30 mm` daripada `MAE per bingkai` pada seluruh model (mis. CNN `12.4020 mm` vs `12.6168 mm`; BiGRU `11.4924 mm` vs `11.7722 mm`; Transformer `13.3598 mm` vs `13.4988 mm`), menunjukkan bahwa perataan beberapa bingkai dalam satu kondisi meredam fluktuasi prediksi antarfoto.
3. Penambahan augmentasi geser horizontal meningkatkan akurasi pada **CNN** (`13.6972 mm` → `12.3042 mm`), tetapi justru menurunkan akurasi pada model berbasis urutan/token posisi seperti **BiGRU** (`10.8041 mm` → `13.1742 mm`) dan **Transformer** (`12.5997 mm` → `13.5669 mm`).

### Interpretasi Mekanistik
- **Mengapa Ridge (`13.94 mm`) mengalahkan penebak tetap (`24.91 mm`) & Non-DL Profil+RF (`21.24 mm`):** Regresi Ridge bekerja langsung pada seluruh vektor piksel 2D sehingga masih menangkap gradien terang-gelap global antara bagian udara dan air, sedangkan metode deteksi "garis air" / profil rata-rata horizontal meruntuhkan informasi 2D menjadi satu kurva 1D yang mudah terkecoh oleh pantulan dinding akrilik, meniskus cekung, dan pergeseran posisi wadah antarsesi.
- **Efek geser wadah yang berbeda antararsitektur:** Pada CNN, filter konvolusi 2D bersifat ekuivarian terhadap translasi; augmentasi geser horizontal memaksa kernel fokus pada batas permukaan air dan mengabaikan tepi wadah yang bergeser antarsesi. Sebaliknya, pada BiGRU (urutan baris dari atas ke bawah) dan Transformer (positional embedding patch), informasi posisi tinggi air sudah terkode pada koordinat spasial/baris, sementara pada sampel 125 bingkai, Transformer tanpa pretraining juga mengalami varians antar-seed yang lebih lebar (`±2.87 mm`).

### Dugaan
- **Dugaan efek penguncian posisi wadah:** Apabila dudukan mekanis wadah B dikunci secara tetap terhadap kamera sehingga pergeseran horizontal/vertikal ROI dihilangkan, varians antarblok diperkirakan turun signifikan dan selisih akurasi antara model ringan (`BiGRU` / `CNN`) dan `ResNet-18` akan semakin menyempit tanpa memerlukan augmentasi geser agresif.

---

## Rekomendasi

### Purwarupa B-min (Jalur Terpilih untuk Inferensi Meja)
- **Jalur terpilih:** **RNN BiGRU (`models/123450043/`, varian `S0`)** diekspor ke `results/purwarupa/model_terpilih.onnx` (skrip ekspor: `ekspor_onnx.py`, skrip inferensi: `inferensi.py`).
- **Alasan pemilihan (akurasi + latensi/ukuran):**
  - **Akurasi:** Pada data acuan Sprint 2 (`data/cropped_blok_mm/dataset.npz`, `data_hash: 417c70ad079cdb5a`), BiGRU `S0` mencapai `val_mae = 11.7722 ± 0.7311 mm` (`val_mae_kondisi = 11.4924 ± 0.6487 mm`) dari 3 seed — menurunkan MAE kondisi **45.17%** dibanding pembanding non-DL `N1` (`20.9598 ± 0.3896 mm`), dan hanya terpaut `~0.70 mm` dari jalur TL ResNet-18 (`10.7959 ± 0.5607 mm`).
  - **Ukuran & Latensi:** Berkas ONNX BiGRU hanya berukuran **355.35 KB** (jauh lebih ringan dibanding ResNet-18 yang ~42.7 MB maupun CNN ~1.6 MB) dengan latensi inferensi CPU **0.694 ms** per bingkai ROI `224×224` (ONNX Runtime `CPUExecutionProvider`), jauh di bawah anggaran interval kamera meja (`500 ms`).
- **Rekomendasi Ambang Kontrol Pompa (dalam satuan `mm`):**
  - Dengan ketidakpastian validasi `MAE ≈ 11.5 mm` pada rentang aman `15–80 mm`, batas bawah penyalaan pompa disarankan pada **$\le 20\text{ mm}$** (margin aman di atas `0 mm` untuk mencegah pompa berjalan kering) dan batas atas pematian pompa pada **$\ge 75\text{ mm}$** (margin aman di bawah batas latih `84 mm` / kapasitas penuh `98 mm` untuk mencegah luapan).
- **Batas berlaku:** Model dilatih pada Blok 1 (`0.0–84.0 mm`), sehingga prediksi pada tinggi ekstrem (`0 mm` dan `98 mm` di Blok 2) mengalami galat lebih besar (`~24–27 mm`) karena keterbatasan sampel ekstrem di data latih.

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Ablation / Tugas Sampingan | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| Dea Amanda | `123450006` | CNN (`sprint2_cnn.py`) | Ablation CNN `S0_baseline` vs `S1_aug_wd` (geser + WD) & 3 seed; Integrator `run_all.py` (`#25`) & Koordinator `reports/tim.md` (`#28`) | Ringkasan, Protokol, Hasil CNN, Analisis mekanistik, Pembagian kerja |
| Anggota Jalur TL (`123450038`) | `123450038` | Transfer Learning (`sprint2_tl.py`) | Ablation TL ResNet-18 `T0` vs `T1` vs `T2` & 3 seed | Hasil & analisis jalur Transfer Learning ResNet-18 |
| Anggota Jalur RNN (`123450043`) | `123450043` | RNN BiGRU & Non-DL (`run.py`) | Ablation BiGRU `S0` vs `S1`, ablation Non-DL `N0` vs `N1` (Profil+RF), 3 seed, serta ekspor ONNX B-min | Hasil BiGRU & Non-DL, evaluasi latensi ONNX, Rekomendasi Purwarupa B-min |
| Anggota Jalur Transformer (`123450047`) | `123450047` | Transformer (`run_sprint2.py`) | Pemotong dataset blok (`pemotong.py`), `PROTOKOL.md`, ablation Transformer `S0` vs `S1` & 3 seed | Protokol pemotongan blok & hasil eksperimen Transformer |

### Komponen yang Tidak Tersedia dan Dampaknya pada Komparasi
- **Entri pembaruan Sprint 2 pada `AI_LOG.md` untuk NIM `123450038` dan `123450047`:** Keduanya sudah mencatatkan log pemakaian AI pada fase penyusunan model dasar dan protokol blok, tetapi belum menambahkan baris khusus aktivitas penyempurnaan Sprint 2 hingga laporan ini dikompilasi (tidak memengaruhi keabsahan maupun kelengkapan angka komparasi 3 seed seluruh jalur).
