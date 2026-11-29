# AI_LOG — Tim 02 (Ruang Cerdas 5 Volt)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-29 | 123450038 | Bravais AI | Diskusi penanganan koma desimal `label.csv`, diagnosis ResNet-18 TL (`models/123450038/run.py`) vs baseline Ridge + normalisasi ganda, dan error dimensi NCHW pada `models/123450006/run.py` | Menerapkan `.replace(",", ".")` khusus pada `row["tinggi_air_mm"]` setelah `csv.DictReader` memisahkan kolom, membedakan dampak normalisasi ganda vs kapasitas model untuk rencana Sprint 2, serta menambahkan pengecekan shape NCHW di `_ke_tensor_citra` sebelum transpose dan memverifikasi `run_all.py` |
