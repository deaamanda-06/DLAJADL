# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

### Purwarupa B-min (Jalur Terpilih untuk Inferensi Meja)
- **Jalur terpilih:** **RNN BiGRU (`models/123450043/`, varian `S0`)** diekspor ke `results/purwarupa/model_terpilih.onnx` (skrip ekspor: `ekspor_onnx.py`, skrip inferensi: `inferensi.py`).
- **Alasan pemilihan (akurasi + latensi/ukuran):**
  - **Akurasi:** Pada data acuan Sprint 2 (`data/cropped_blok_mm/dataset.npz`, `data_hash: 417c70ad079cdb5a`), BiGRU `S0` mencapai `val_mae = 11.7722 ± 0.7311 mm` (`val_mae_kondisi = 11.4924 ± 0.6487 mm`) dari 3 seed — menurunkan MAE kondisi **45.17%** dibanding pembanding non-DL `N1` (`20.9598 ± 0.3896 mm`), dan hanya terpaut `~0.70 mm` dari jalur TL ResNet-18 (`10.7959 ± 0.5607 mm`).
  - **Ukuran & Latensi:** Berkas ONNX BiGRU hanya berukuran **355.35 KB** (jauh lebih ringan dibanding ResNet-18 yang ~42–43 MB) dengan latensi inferensi CPU **0.694 ms** per bingkai ROI `224×224` (ONNX Runtime `CPUExecutionProvider`), jauh di bawah anggaran interval kamera meja (`500 ms`).
- **Batas berlaku:** Model dilatih pada Blok 1 (`0.0–84.0 mm`), sehingga prediksi pada tinggi ekstrem (`0 mm` dan `98 mm` di Blok 2) mengalami galat lebih besar (~24–27 mm) karena keterbatasan sampel ekstrem di data latih.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
