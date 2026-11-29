<<<<<<< HEAD
# AI_LOG — Tim 02
=======
# AI_LOG — Tim 2 (Ruang Cerdas 5 Volt)
>>>>>>> origin/main

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya). Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak", melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
<<<<<<< HEAD
|---|---|---|---|---|
| 2026-11-28 | 123450047 | Claude | Langkah kerja tiket pemotong + PROTOKOL.md; analisis kenapa split per kondisi bocor antar blok | Split per blok saya putuskan sendiri (uji = blok tertinggi); saya jalankan semua perintah dan cek hasilnya sendiri |
| 2026-11-28 | 123450047 | Claude | Kode `pemotong.py` (split per blok, buang 1 detik pertama) dan `tests/test_protokol.py` | Saya tempel dan jalankan sendiri; angka 208/40/125 saya cocokkan dengan data. Dugaan AI soal 2 frame hilang (kondisi 43, 48) ternyata salah, penyebab sebenarnya jitter waktu kamera setelah saya cek data |
| 2026-11-28 | 123450047 | Claude | Draf isi `PROTOKOL.md` dan deskripsi PR #20 | Baris "Disetujui pembimbing" saya ganti jadi "menunggu persetujuan"; metrik utama ditetapkan MAE (mm); angka kondisi saya verifikasi dengan perintah |

| 2026-11-28 | 123450047 | Claude | Menelusuri hasil Transformer, hash, dan satuan data (cm vs mm) | Saya jalankan sendiri semua perintah dan memeriksa angkanya di terminal; pakai hash MANIFEST 417c70ad079cdb5a, bukan hash lama |
| 2026-11-28 | 123450047 | Claude | Membuat models/123450047/run_blok.py (Transformer pada dataset acuan blok_mm) | Menempatkan berkas, menjalankan tes lalu pelatihan 30 epoch seed 1, memeriksa metrics.json (hash, n_val 123, satuan mm) |
| 2026-11-29 | 123450047 | Claude | Menyusun langkah commit, PR| Menyesuaikan isi dengan hasil sebenarnya dan lokasi berkas tim |
=======
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-12 | 123450047 | Gemini | kerangka skrip pemotong ROI tetap dan validasi data sesi meja (`PROTOKOL.md`) | menyesuaikan koordinat bounding box wadah B dan aturan pembuangan 1 detik pertama sesuai data sesi meja 75 kondisi |
| 2026-11-18 | 123450043 | ChatGPT | kerangka pembanding non-DL (profil kecerahan + regresi linear/MLP) | mengubah ekstraksi fitur profil intensitas vertikal agar sesuai dimensi ROI 224×224 dan pembagian blok |
| 2026-11-21 | 123450006 | Gemini | struktur arsitektur CNN dari nol (`models/123450006/run.py`) dan ekspor ONNX | memperbaiki ukuran kernel konvolusi, menambahkan normalisasi dari data latih saja, serta menyelaraskan skema output `metrics.json` |
| 2026-11-24 | 123450038 | ChatGPT | penyesuaian backbone Transfer Learning (`models/123450038/run.py`) untuk regresi tinggi air | mengganti layer kepala klasifikasi menjadi regresi linear tunggal, membekukan layer awal, dan menyesuaikan seed pelatihan |
| 2026-11-25 | 123450043 | ChatGPT | pemetaan baris piksel citra menjadi sekuens untuk model RNN/GRU (`models/123450043/run.py`) | mengatur ulang dimensi urutan baris citra 224×224 dan menambahkan penyimpanan prediksi validasi (`pred_val.npy`) |
| 2026-11-26 | 123450047 | Gemini | implementasi Transformer encoder berbasis patch citra (`models/123450047/run.py`) | menyesuaikan ukuran patch, dimensi embedding agar tidak overfitting pada 75 kondisi, serta format evaluasi blok |
| 2026-11-29 | 123450006 | Bravais & Gemini | validasi skema `metrics.json` dan integrasi evaluasi seluruh jalur (`run_all.py`) | memverifikasi kesesuaian `data_hash` (`3988fb57c56bfc12`) antaranggota dan menyusun tabel rekapitulasi di `reports/hasil_komparasi.md` |
>>>>>>> origin/main
