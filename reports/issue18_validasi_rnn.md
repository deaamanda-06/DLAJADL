# Bukti Penyelesaian Issue #18 - RNN Seed 1

## 1. Identitas pekerjaan

- Issue: #18
- NIM: 123450043
- Model: Bidirectional GRU
- Seed: 1
- Kasus: Regresi tinggi air
- Perangkat: CPU laptop

## 2. Bukti integrasi

Pelatihan RNN awal telah diintegrasikan melalui:

- PR #15:
  https://github.com/deaamanda-06/DLAJADL/pull/15
- Merge commit: 003c8aa
- Commit pelatihan: fded9d7

Dataset acuan berbasis blok dan artefak RNN terbaru
tersedia setelah integrasi PR #21 (Issue #5).

- PR #21:
  https://github.com/deaamanda-06/DLAJADL/pull/21
- Merge commit: cda2c69

## 3. Dataset primer acuan

- Sesi: sesi-20261116-095756
- Data hash: 417c70ad079cdb5a
- Satuan target: mm
- Train: 125 frame, blok 1
- Validation: 123 frame, blok 2
- Test: 125 frame, blok 3
- Evaluasi performa test: tidak dilakukan

Hasil validasi integritas dataset:

- Hash array: MATCH
- Hash label sumber: MATCH
- Hash index: MATCH
- Kondisi lintas split: 0
- Blok lintas split: 0
- Frame duplikat: 0
- Exit code: 0

## 4. Hasil pelatihan seed 1

| Metrik | RNN GRU | Baseline |
|---|---:|---:|
| MAE (mm) | 10.963981 | 24.913335 |
| RMSE (mm) | 15.235911 | 28.414566 |
| R2 | 0.712466 | -0.000081 |
| n_val | 123 | 123 |
| n_test | 0 | 0 |
| Durasi (detik) | 25.3 | 1.3 |

Penurunan MAE terhadap baseline tersebut: 55.99%.

Kedua artefak menggunakan dataset, satuan target,
seed, dan jumlah validasi yang sama.

## 5. Pemeriksaan artefak

Pemeriksaan lokal menghitung ulang metrik dari
pred_val.npy menggunakan label validasi dataset
acuan dan fungsi resmi metrik_regresi.

Hasil pemeriksaan RNN:

- Struktur JSON: PASS
- Kesesuaian hash: PASS
- Shape prediksi: (123,)
- Prediksi finite: PASS
- val_mae: MATCH
- val_rmse: MATCH
- val_r2: MATCH

Pemeriksaan baseline juga menghasilkan seluruh
metrik MATCH.

Status pemeriksaan lokal: BERHASIL.
Exit code: 0.

## 6. Reproduksi pemeriksaan

Jalankan dari akar repository setelah dataset
primer acuan tersedia:

    python -m src.protokol.data_blok
    python models/123450043/validasi_artefak.py

Untuk mereproduksi pelatihan apabila diperlukan:

    python models/123450043/run_blok.py --seed 1

Pelatihan ulang tidak diperlukan untuk pemeriksaan
konsistensi artefak yang sudah tersedia.

## 7. Lokasi artefak

- models/123450043/run_blok.py
- models/123450043/validasi_artefak.py
- results/123450043/blok_mm/metrics.json
- results/123450043/blok_mm/pred_val.npy

Artefak pada results/123450043/metrics.json
merupakan hasil historis dengan dataset sebelumnya
dan tidak digunakan untuk komparasi berbasis blok.

## 8. Batasan

- Pemeriksaan ini merupakan validasi lokal,
  bukan status pemeriksaan resmi Workbench.
- Kesamaan hash seluruh model anggota tim belum
  dinyatakan terverifikasi.
- Komparasi hanya berlaku terhadap baseline
  berbasis blok yang diperiksa.
- Evaluasi test dan eksperimen tiga seed tidak
  dilakukan dalam penyelesaian Issue #18.
- Dataset primer tetap berada di lingkungan lokal
  dan tidak ditambahkan ke commit.
- Modul starter src/common tidak diubah.
