
# Catatan Model RNN - Enggli Rahmadhani

## Arsitektur Model
Menggunakan GRU (Gated Recurrent Unit) untuk memproses citra wadah berukuran 224x224 sebagai urutan 224 timestep.

Setiap timestep merepresentasikan satu baris citra dengan 672 fitur (224 x 3 kanal RGB).

Hidden size: 48
Output: 1 nilai kontinu (tinggi air dalam mm).

## Alasan Optimizer
Menggunakan AdamW dengan learning rate 0.001 dan weight decay 0.0001 karena optimizer ini menggunakan adaptasi learning rate serta regularisasi bobot.

## Regularisasi
- Dropout: 0.1
- Weight decay: 0.0001
- Gradient clipping: 1.0

## Pengaturan Training
- Batch size: 16
- Epoch: 5
- Loss function: Mean Squared Error (MSE)
- Seed: 1

## Pengujian Data Simulasi
Program berhasil dijalankan sampai akhir menggunakan data simulasi.

RMSE: 121.133204
MAE: 109.660160
R2: -4.541463
Durasi: 9.2 detik

Catatan: Hasil ini hanya untuk menguji alur program dan bukan hasil eksperimen data primer.

## Pencarian Hyperparameter
Belum dilakukan. Pengaturan saat ini merupakan konfigurasi awal untuk smoke test.

## Ablation
Belum dilakukan. Direncanakan pada tahap eksperimen berikutnya.

## Hasil 3 Seed
Belum dilakukan. Menunggu data primer dan konfigurasi akhir.

## Eksperimen Data Primer Berbasis Blok - Issue #18

Implementasi terbaru menggunakan run_blok.py dengan
dataset acuan hasil penyelesaian Issue #5.

Konfigurasi aktual:

- Arsitektur: Bidirectional GRU
- Input: RGB 224 x 224
- Average pooling: 4 x 4
- Timestep: 56
- Fitur per timestep: 168
- Hidden size: 64
- Dropout: 0.2
- Optimizer: Adam
- Learning rate: 0.001
- Loss: SmoothL1Loss
- Epoch: 30
- Batch size: 16
- Seed: 1
- Pemilihan hasil: MAE validasi terendah
- Normalisasi: statistik data training
- Satuan prediksi: mm

Dataset:

- Data hash: 417c70ad079cdb5a
- Train: 125 frame
- Validation: 123 frame
- Test dievaluasi: 0 frame

Hasil validasi:

- MAE: 10.963981 mm
- RMSE: 15.235911 mm
- R2: 0.712466
- Durasi: 25.3 detik
- Penurunan MAE terhadap baseline: 55.99%

Hasil penghitungan ulang dari pred_val.npy
sesuai dengan seluruh nilai pada metrics.json.

Artefak eksperimen primer berbasis blok berada
di results/123450043/blok_mm/.

Konfigurasi dan hasil yang ditulis pada bagian
sebelumnya merupakan catatan eksperimen historis.

Bukti pemeriksaan:
reports/issue18_validasi_rnn.md
