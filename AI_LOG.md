# AI_LOG — Tim 02

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-28 | 123450047 | Claude | Langkah kerja tiket pemotong + PROTOKOL.md; analisis kenapa split per kondisi bocor antar blok | Split per blok saya putuskan sendiri (uji = blok tertinggi); saya jalankan semua perintah dan cek hasilnya sendiri |
| 2026-11-28 | 123450047 | Claude | Kode `pemotong.py` (split per blok, buang 1 detik pertama) dan `tests/test_protokol.py` | Saya tempel dan jalankan sendiri; angka 208/40/125 saya cocokkan dengan data. Dugaan AI soal 2 frame hilang (kondisi 43, 48) ternyata salah, penyebab sebenarnya jitter waktu kamera setelah saya cek data |
| 2026-11-28 | 123450047 | Claude | Draf isi `PROTOKOL.md` dan deskripsi PR #20 | Baris "Disetujui pembimbing" saya ganti jadi "menunggu persetujuan"; metrik utama ditetapkan MAE (mm); angka kondisi saya verifikasi dengan perintah |

| 2026-11-28 | 123450047 | Claude | Menelusuri hasil Transformer, hash, dan satuan data (cm vs mm) | Saya jalankan sendiri semua perintah dan memeriksa angkanya di terminal; pakai hash MANIFEST 417c70ad079cdb5a, bukan hash lama |
| 2026-11-28 | 123450047 | Claude | Membuat models/123450047/run_blok.py (Transformer pada dataset acuan blok_mm) | Menempatkan berkas, menjalankan tes lalu pelatihan 30 epoch seed 1, memeriksa metrics.json (hash, n_val 123, satuan mm) |
| 2026-11-29 | 123450047 | Claude | Menyusun langkah commit, PR| Menyesuaikan isi dengan hasil sebenarnya dan lokasi berkas tim |