"""Skrip inferensi ringan Purwarupa B-min (dan opsi B-penuh ambang pompa).

    python inferensi.py [--ambang 70.0]

Memuat model ONNX terpilih (``results/purwarupa/model_terpilih.onnx``) dengan
ONNX Runtime CPU, mengukur ukuran berkas (KB) dan latensi satu bingkai ROI (ms),
serta menampilkan 5 contoh inferensi dari data validasi (bukan data uji).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.protokol import data_blok  # noqa: E402

ONNX_PATH = ROOT / "results" / "purwarupa" / "model_terpilih.onnx"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ambang", type=float, default=70.0, help="ambang tinggi air (mm) untuk kontrol pompa")
    a = ap.parse_args()

    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"{ONNX_PATH} belum ada. Jalankan: python ekspor_onnx.py")

    ukuran_kb = ONNX_PATH.stat().st_size / 1024.0
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    _, _, X_va, y_va, _, _ = data_blok.muat()
    X_va = np.asarray(X_va, dtype=np.float32)
    if X_va.max() > 1.5:
        X_va = X_va / 255.0
    y_va = np.asarray(y_va, dtype=np.float32).reshape(-1)

    idx_path = ROOT / "data" / "cropped_blok_mm" / "index.csv"
    with idx_path.open(encoding="utf-8-sig", newline="") as f:
        val_rows = [
            r for r in csv.DictReader(f) if r["split"].strip().lower() in ("val", "validation", "validasi")
        ]

    # Benchmark latensi satu bingkai ROI 224x224 di CPU
    contoh_1 = X_va[:1]
    for _ in range(10):
        sess.run(None, {in_name: contoh_1})
    n_iter = 100
    t0 = time.perf_counter()
    for _ in range(n_iter):
        sess.run(None, {in_name: contoh_1})
    latensi_ms = (time.perf_counter() - t0) / n_iter * 1000.0

    # Pilih 5 contoh dari kondisi berbeda di data validasi (termasuk rendah, sedang, tinggi)
    urut = np.argsort(y_va)
    pilih_pos = np.linspace(0, len(urut) - 1, 5, dtype=int)
    indeks_contoh = urut[pilih_pos]

    print(f"Model ONNX     : {ONNX_PATH.relative_to(ROOT)}")
    print(f"Ukuran berkas  : {ukuran_kb:.2f} KB")
    print(f"Latensi CPU    : {latensi_ms:.3f} ms / bingkai ROI (224x224)")
    print(f"Ambang pompa   : >= {a.ambang:.1f} mm -> MATIKAN POMPA\n")

    print("| Kondisi | Berkas Frame | Label Asli (mm) | Prediksi ONNX (mm) | Galat Absolut (mm) | Status Pompa (B-penuh) |")
    print("|---:|---|---:|---:|---:|---|")
    for idx in indeks_contoh:
        pred = float(sess.run(None, {in_name: X_va[idx : idx + 1]})[0][0])
        lbl = float(y_va[idx])
        err = abs(pred - lbl)
        row = val_rows[idx]
        aksi = "MATIKAN POMPA" if pred >= a.ambang else "POMPA SIAP/NYALA"
        print(f"| {row['kondisi_no']} | {row['berkas']} | {lbl:.1f} | {pred:.2f} | {err:.2f} | {aksi} |")


if __name__ == "__main__":
    main()
