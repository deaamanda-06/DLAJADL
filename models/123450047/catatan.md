# Catatan model (benget - 123450047- kelompok 2)

## Alasan optimizer

AdamW dipilih untuk mengoptimalkan parameter Transformer Encoder.
AdamW memisahkan weight decay dari pembaruan gradien (decoupled),
sehingga regularisasi L2 tetap konsisten pada learning rate adaptif.
Konfigurasi awal: learning rate 0.001, weight decay 0.0001,
batch size 16, loss MSE (regresi tinggi air dalam mm; target
dinormalisasi dengan statistik data latih).

## Regularisasi

- Weight decay 0.0001 (melalui AdamW).
- Dropout 0.1 pada encoder layer dan regression head.
- Gradient clipping (max norm 1.0).
- Normalisasi per kanal dari data latih saja (mencegah kebocoran).
- Split per blok/kondisi, bukan per citra acak, sehingga tidak ada kebocoran frame.

## Pencarian hyperparameter (tabel)

Sprint 1 menjalankan konfigurasi awal 5 epoch, kemudian di Sprint 2 jumlah epoch dinaikkan menjadi 30 epoch pada dataset acuan `cropped_blok_mm` (`data_hash: 417c70ad079cdb5a`) dengan mempertahankan arsitektur encoder Transformer kecil (`d_model=64`, `head=4`, `layer=2`, `patch=16`).

| No | Dataset | LR | Weight decay | Dropout | Batch | Epoch | d_model | Head | Layer | MAE val (mm) | RMSE val (mm) | R2 val |
|----|---------|--------|--------|-----|----|---|----|---|---|-------|-------|-------|
| 1 (Sprint 1) | cropped (awal) | 0.001 | 0.0001 | 0.1 | 16 | 5 | 64 | 4 | 2 | 1.671 | 1.994 | 0.349 |
| 2 (Sprint 2) | cropped_blok_mm | 0.001 | 0.0001 | 0.1 | 16 | 30 | 64 | 4 | 2 | 12.818 | 18.344 | 0.583 |

## Ablation (>= 2)

Dilakukan dua variasi/ablation pada `seed = 1` menggunakan dataset acuan Tim 02 (`data_hash: 417c70ad079cdb5a`, split blok 1 latih / blok 2 validasi):
1. **Ablation 1 (Metrik Evaluasi — M0 vs M1):** MAE atas seluruh bingkai validasi (M0) dibandingkan dengan MAE setelah merata-ratakan prediksi per `kondisi_no` (M1).
2. **Ablation 2 (Augmentasi Input — S0 vs S1):** Tanpa augmentasi (S0) dibandingkan dengan augmentasi geser horizontal acak $\le 12\%$ lebar ROI + variasi kecerahan $\pm 10\%$ (S1).

| Varian | Deskripsi Perubahan | Seed | MAE Val M0 - Per Bingkai (mm) | MAE Val M1 - Per Kondisi (mm) | RMSE Val (mm) | R2 Val |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S0 (Baseline) | Tanpa augmentasi (konfigurasi dasar blok mm) | 1 | 12.8183 | 12.5997 | 18.3445 | 0.5832 |
| S1 (Augmentasi) | Geser horizontal acak <= 12% lebar ROI + kecerahan +-10% | 1 | 13.7742 | 13.5669 | 18.3431 | 0.5832 |

- **Kesimpulan Ablation 1 (M0 vs M1):** Merata-ratakan prediksi bingkai per `kondisi_no` terlebih dahulu (M1) memberikan bobot evaluasi yang lebih adil di seluruh 25 kondisi validasi dan menghasilkan MAE lebih rendah dibandingkan rata-rata mentah per bingkai (12.5997 mm vs 12.8183 mm).
- **Kesimpulan Ablation 2 (S0 vs S1):** Augmentasi geser horizontal acak $\le 12\%$ dan variasi kecerahan $\pm 10\%$ justru meningkatkan MAE validasi dari 12.5997 mm menjadi 13.5669 mm karena menggeser referensi garis skala tetap di dalam ROI, sehingga S0 (tanpa augmentasi) dipilih sebagai konfigurasi akhir.

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir: **S0 (Encoder Transformer kecil tanpa augmentasi, 30 epoch)** dijalankan pada `seed = 1, 2, 3` (data uji/test tetap tertutup tanpa `--final`).

| Seed | MAE Val M0 - Per Bingkai (mm) | MAE Val M1 - Per Kondisi (mm) | RMSE Val (mm) | R2 Val |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 12.8183 | 12.5997 | 18.3445 | 0.5832 |
| 2 | 16.6627 | 16.5297 | 23.3463 | 0.3249 |
| 3 | 11.0154 | 10.9501 | 14.1839 | 0.7508 |
| **Rerata ± Std** | **13.4988 ± 2.8845** | **13.3598 ± 2.8664** | **18.6249 ± 4.5876** | **0.5529 ± 0.2146** |

## Batas Data & Temuan Sprint 2

- Dataset acuan (`data_hash: 417c70ad079cdb5a`) memakai sesi meja `20261116-095756`, ROI Wadah B `224x224` dengan split per blok: latih 125 frame (blok 1), validasi 123 frame (blok 2), dan uji 125 frame (blok 3, belum dievaluasi).
- Dinding wadah bening dengan latar kertas skala membuat batas meniskus air memiliki kontras rendah pada beberapa ketinggian sehingga menimbulkan fluktuasi antar-seed (simpangan baku MAE M1 sebesar 2.8664 mm) dan membatasi penurunan galat tanpa tambahan variasi pencahayaan pada data primer.