# Log Penggunaan AI (AI Usage Log) — Sprint 1

**Tim:** Tim 2 — Capstone Deep Learning: Ruang Cerdas 5 Volt  
**Kasus:** Taksiran Tinggi Air di Wadah B dari Citra (`deaamanda-06/DLAJADL`)  
**Periode:** Sprint 1 (2 November – 30 November 2026)  

Dokumen ini merangkum pemanfaatan alat bantu kecerdasan buatan (Bravais DSWorkbench dan AI eksternal) oleh seluruh anggota tim selama Sprint 1, beserta langkah verifikasi mandiri yang dilakukan sebelum penggabungan kode ke cabang `main`.

---

## Ringkasan Penggunaan AI per Anggota

| NIM | Nama Anggota | Peran & Jalur Model | Alat AI yang Digunakan | Tujuan Penggunaan Utama | Verifikasi & Validasi Mandiri |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `123450006` | **Dea Amanda** | Koordinator & Jalur CNN (`models/123450006/run.py`) | Bravais DSWorkbench, Gemini | Penyusunan kerangka arsitektur CNN dari nol, debugging dimensi tensor/ekspor ONNX, validasi format `metrics.json`, serta penyusunan rekapitulasi komparasi (`reports/hasil_komparasi.md`). | Menjalankan pelatihan lokal di VS Code pada data primer meja (75 kondisi, 3 blok, seed 1; `data_hash: 3988fb57c56bfc12`), memverifikasi metrik (`Val MAE = 0.8464 mm`, `Val RMSE = 1.3083 mm`, `Val R2 = 0.7198`), serta menguji integrasi melalui `run_all.py`. |
| `123450038` | **Hanna Gresia Sinaga** | Reproduksi Demo & Jalur Transfer Learning (`models/123450038/run.py`) | Bravais DSWorkbench, Gemini / ChatGPT | Penyesuaian prapemrosesan citra 224×224 untuk backbone Transfer Learning, penataan skrip ekspor metrik, serta persiapan alur demonstrasi Sprint 1. | Melatih model pada data primer meja seed 1, memvalidasi keluaran `results/123450038/metrics.json` (`Val MAE = 1.0178 mm`, `Val RMSE = 1.4229 mm`, `Val R2 = 0.6685`), serta memastikan skrip dapat direproduksi pada `run_all.py`. |
| `123450043` | **Enggli Rahmadhani** | Analis Utama & Jalur RNN/GRU (`models/123450043/run.py`) | Bravais DSWorkbench, Gemini / ChatGPT | Perancangan pemetaan baris piksel citra menjadi sekuens untuk lapisan RNN/GRU serta penyusunan analisis pembanding non-DL (profil kecerahan + regresi linear/MLP). | Menguji model pembanding non-DL (`Val MAE = 0.8453 mm`) dan pelatihan RNN seed 1 (`Val MAE = 1.1942 mm`, `Val RMSE = 1.7041 mm`, `Val R2 = 0.5245`), lalu memverifikasi skema `results/123450043/metrics.json`. |
| `123450047` | **Benget Sidabutar** | Penjaga Data & Jalur Transformer (`models/123450047/run.py`) | Bravais DSWorkbench, Gemini / ChatGPT | Pembuatan skrip pemotong ROI tetap (`PROTOKOL.md`), validasi integritas `MANIFEST.json`, serta implementasi Transformer encoder berbasis patch citra. | Memeriksa kelengkapan 75 kondisi data sesi meja dan `data_hash`, menguji model Transformer seed 1 (`Val MAE = 1.7295 mm` pada split validasi; `12.8183 mm` pada evaluasi blok penuh), dan memvalidasi `results/123450047/metrics.json`. |

---

## Catatan Kepatuhan & Integritas Akademik

1. **Tanggung Jawab Kode:** Seluruh kode yang dihasilkan atau dibantu oleh AI telah ditinjau, disesuaikan dengan `src/protokol/PROTOKOL.md`, dan dijalankan secara langsung di lingkungan lokal masing-masing anggota sebelum diajukan melalui Pull Request.
2. **Validasi Artefak:** Keabsahan seluruh berkas `results/<nim>/metrics.json` telah dikonfirmasi menggunakan skrip evaluasi resmi tim (`src/common/evaluate.py` dan `run_all.py`) pada cabang `main`.
3. **Jejak Percakapan:** Riwayat diskusi teknis dengan asisten **Bravais** tersimpan di masing-masing akun DSWorkbench anggota dan siap ditunjukkan pada sesi wawancara akhir.
