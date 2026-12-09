# Protokol evaluasi tim — Tim 02 (Ruang Cerdas 5 Volt)

**Status:** Dibekukan untuk Sprint 2 (`data_hash`: `417c70ad079cdb5a`)

## Identitas dan spesifikasi baku Sprint 2

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Taksiran tinggi air di wadah B dari citra (regresi mm) |
| Sumber dataset | Data meja uji, sesi simulasi (`tim02_sesi-20261116-095756.tar.gz` → `data/sesi-20261116-095756/`); digunakan **apa adanya** tanpa pengambilan data ulang |
| Dataset acuan dibekukan | `data/cropped_blok_mm/dataset.npz` & `data/cropped_blok_mm/index.csv` (dibuat oleh `python -m src.protokol.pemotong_blok`, dimuat oleh `src/protokol/data_blok.py`) |
| Jenis tugas (`TUGAS`) | regresi |
| Target / label | `tinggi_air_mm` dalam satuan **milimeter (`mm`)**, dikonversi dari label sumber `cm` (`tinggi_mm = tinggi_cm × 10`), rentang aktual `0.0 – 98.0 mm` (75 kondisi / 3 ulangan blok) |
| Masukan | Citra `kamera/` `1280×720`, 1 frame per 0,5 detik |
| Pemilihan frame | Frame saat air diam: `t_selesai_host + 2.0` s.d. `min(t_selesai_host + 4.5, t_catat_host - 1.0)`, maksimum 5 frame per kondisi. 1 detik pertama setiap kondisi selalu dibuang |
| Satuan pemisahan | Pemisahan penuh berdasarkan `ulangan_blok` (0 kondisi lintas split, 0 blok lintas split):<br>• **Latih (`train`):** Blok 1 — 25 kondisi, 125 frame (`0–84 mm`)<br>• **Validasi (`val`):** Blok 2 — 25 kondisi, 123 frame (`0–98 mm`)<br>• **Uji (`test` / `--final`):** Blok 3 — 25 kondisi, 125 frame (`0–94 mm`) |
| Ukuran data latih / validasi / uji | 125 / 123 / 125 citra (25 / 25 / 25 kondisi) |
| Catatan ukuran | Kondisi 43 dan 48 (Blok 2 / validasi) masing-masing hanya 4 frame karena jitter waktu kamera pada batas jendela; 73 kondisi lainnya 5 frame |
| Praproses yang sama untuk semua model | Potong ROI Wadah B `(820, 300, 1140, 720)` → resize `224×224` RGB, skala `[0, 1]` (`float32`, format `NCHW`), lalu standardisasi per kanal dengan `mean`/`std` dari **data latih (`X_train`) saja** |
| Metrik evaluasi | • **Utama:** **MAE (mm)** keseluruhan frame dan **MAE per kondisi** (untuk mengompensasi jumlah frame per kondisi yang tidak seimbang)<br>• **Pendamping:** **RMSE (mm)** dan **R²** |
| Aturan ablation & reproduksibilitas | Semua variasi/*ablation* dan evaluasi **3 seed** pada konfigurasi akhir memakai dataset acuan dan split yang sama. Perubahan parameter protokol karena *ablation* (misalnya panjang jendela) wajib ditulis di bagian Log Perubahan dokumen ini |
| Visualisasi contoh inferensi | Menyimpan contoh citra ROI Wadah B (`224×224`, tanpa objek manusia) beserta target aktual vs prediksi (`mm`) untuk mengevaluasi pengaruh pergeseran wadah di ROI |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | **Tertutup (`0` frame dievaluasi di Sprint 2).** Hanya dijalankan sekali oleh Penjaga Data pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | `417c70ad079cdb5a` (SHA-256 lengkap: `417c70ad079cdb5a220d2a6ff796144aada403d4a8e8597d65e40e88e8d31e4e`) |
| Pemeriksaan otomatis | `pytest tests/test_protokol.py`: subset terisi, tanpa kebocoran kondisi/berkas/blok lintas split, pemisahan per blok, satuan label dalam `mm`, normalisasi dari latih saja, 1 detik pertama dibuang, dan konsistensi `data_hash` |

## Log perubahan dari Sprint 1 ke Sprint 2

| Aspek | Sprint 1 (`data/cropped`) | Sprint 2 (`data/cropped_blok_mm`) | Alasan perubahan |
|---|---|---|---|
| Satuan label target | Dibaca langsung dari `label.csv` (`0.0 – 9.8`, satuan aktual `cm` meski nama kolom `tinggi_air_mm`) | Dikonversi eksplisit `× 10` menjadi **milimeter (`0.0 – 98.0 mm`)** | Menindaklanjuti catatan pembimbing terkait keraguan satuan isian (`skala/cm` vs `mm`) agar seluruh model memakai satuan `mm` yang seragam |
| Pemisahan `train` & `val` | Blok 3 sebagai `test`; `train` (42 kondisi) dan `val` (8 kondisi) dipisah acak (`seed 2026`) dari Blok 1 & 2 | Pemisahan penuh per `ulangan_blok`: **Blok 1 = `train`** (25 kondisi), **Blok 2 = `val`** (25 kondisi), **Blok 3 = `test`** (25 kondisi) | Menghilangkan kebocoran korelasi antar-kondisi dari siklus pengisian yang sama antara `train` dan `val` |
| Pipeline & berkas acuan | `src/protokol/pemotong.py` & `src/protokol/data.py` | `src/protokol/pemotong_blok.py` & `src/protokol/data_blok.py` | Membekukan dataset acuan baru dengan `data_hash: 417c70ad079cdb5a` tanpa mengubah data mentah |
| Analisis evaluasi | MAE keseluruhan frame saja | Ditambahkan **MAE per kondisi** dan penyimpanan contoh inferensi ROI wadah | Mengatasi bias bobot dari kondisi berjumlah 4 frame dan mengaudit pergeseran posisi wadah di ROI |

## Batasan dataset dan bukti audit (sah untuk DoD)

1. **Ketidakmonotonan label dalam blok (14 penurunan):** Terjadi 14 kali penurunan tinggi air dalam satu ulangan blok (4 kali di Blok 1, 6 kali di Blok 2, 4 kali di Blok 3) karena pengosongan berulang air dari wadah B ke wadah A saat mendekati kapasitas maksimum. Seluruh 75 kondisi tetap dipertahankan tanpa manipulasi urutan.
2. **Pergeseran wadah di dalam ROI:** Potongan statis `(820, 300, 1140, 720)` mengalami sedikit pergeseran posisi fisik wadah antar-kondisi sehingga menyulitkan generalisasi spasial.
3. **Ketidakseimbangan frame per kondisi:** Sebanyak 73 kondisi memiliki 5 frame, sedangkan Kondisi 43 dan 48 pada Blok 2 (`val`) hanya memiliki 4 frame akibat jitter waktu kamera.
4. **Kegagalan baseline non-DL ("garis air"):** Metode deteksi posisi kandidat garis air dari profil kecerahan dengan regresi linear gagal pada blok validasi (`MAE = 24,91 mm`, `R² = -0,000081`) karena kandidat garis air terkonsentrasi di bagian bawah ROI akibat pantulan cahaya dan pergeseran wadah, sehingga pendekatan Deep Learning (CNN/Transformer/GRU) diperlukan.