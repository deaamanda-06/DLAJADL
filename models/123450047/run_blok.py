"""Transformer Encoder (trf) pada dataset acuan Tim 02: split per blok, target dalam mm.

Memakai ulang arsitektur dan fungsi bantu dari models/123450047/run.py,
hanya sumber data (data_blok), jumlah epoch, dan penyimpanan hasil yang berbeda.

Jalankan dari akar repo:
    python models/123450047/run_blok.py --seed 1
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

AKAR = Path(__file__).resolve().parents[2]

if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol import data_blok as data

# Memuat run.py lama sebagai modul (main() di sana tidak ikut berjalan).
_spec = importlib.util.spec_from_file_location(
    "trf_lama", Path(__file__).with_name("run.py")
)
trf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trf)

NIM = trf.NIM
JALUR = trf.JALUR
PATCH_SIZE = 16
EPOCH = 30  # disamakan dengan GRU (run_blok.py Tim) agar perbandingan adil
BATCH_SIZE = trf.BATCH_SIZE


def prediksi(model, X, y_mean, y_std, batch=32):
    """Prediksi dalam satuan mm."""
    model.eval()
    hasil = []

    with torch.no_grad():
        for awal in range(0, len(X), batch):
            xb = torch.from_numpy(X[awal:awal + batch])
            hasil.append(model(xb).cpu().numpy())

    p = np.concatenate(hasil).reshape(-1) * y_std + y_mean
    return p.astype(np.float32)


def latih_dan_prediksi(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    if data.TUGAS != "regresi":
        raise ValueError("TUGAS harus regresi.")

    # data_blok.muat() hanya memberi train dan validasi (uji tidak dibuka).
    Xtr, ytr, Xva, yva, _, _ = data.muat()

    Xtr = trf.ke_nchw(Xtr, "Xtr")
    Xva = trf.ke_nchw(Xva, "Xva")
    ytr = np.asarray(ytr, dtype=np.float32).reshape(-1)
    yva = np.asarray(yva, dtype=np.float32).reshape(-1)

    # Normalisasi citra hanya dari data training.
    Xtr, Xva, _ = trf.normalisasi_train_only(Xtr, Xva, None)

    y_mean = float(ytr.mean())
    y_std = float(ytr.std())
    if y_std < 1e-6:
        y_std = 1.0
    ytr_scaled = (ytr - y_mean) / y_std

    print("\nBENTUK DATA")
    print("Training :", Xtr.shape, ytr.shape)
    print("Validasi :", Xva.shape, yva.shape)
    print(f"Rentang y_train: {ytr.min():.1f} - {ytr.max():.1f} mm")

    model = trf.PatchTransformerRegressor(
        in_channels=Xtr.shape[1],
        patch_size=PATCH_SIZE,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trf.LEARNING_RATE,
        weight_decay=trf.WEIGHT_DECAY,
    )

    terbaik = float("inf")
    pred_terbaik = None
    epoch_terbaik = 0

    for ep in range(1, EPOCH + 1):
        model.train()
        urutan = np.random.permutation(len(Xtr))

        for awal in range(0, len(Xtr), BATCH_SIZE):
            idx = urutan[awal:awal + BATCH_SIZE]
            xb = torch.from_numpy(Xtr[idx])
            yb = torch.from_numpy(ytr_scaled[idx])

            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        p_val = prediksi(model, Xva, y_mean, y_std)

        if not np.isfinite(p_val).all():
            raise ValueError("Prediksi validasi mengandung NaN atau Inf.")

        mae = float(np.abs(yva - p_val).mean())

        if mae < terbaik:
            terbaik = mae
            pred_terbaik = p_val.copy()
            epoch_terbaik = ep

        if ep == 1 or ep % 5 == 0:
            print(
                f"Epoch {ep:03d}/{EPOCH} | Val MAE: {mae:.4f} mm | "
                f"Terbaik: {terbaik:.4f} mm"
            )

    print("\nHASIL PELATIHAN")
    print("Epoch terbaik :", epoch_terbaik)
    print(f"MAE terbaik   : {terbaik:.6f} mm")

    return pred_terbaik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    print("=" * 60)
    print("CAPSTONE DEEP LEARNING - TRANSFORMER (dataset acuan, mm)")
    print("NIM:", NIM, "| Seed:", a.seed)
    print("=" * 60)

    t0 = time.time()
    pred_val = latih_dan_prediksi(a.seed)
    durasi = time.time() - t0

    out = AKAR / "results" / NIM / "blok_mm"
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "pred_val.npy", np.asarray(pred_val))

    data.simpan_metrik_validasi(
        pred_val=pred_val,
        seed=a.seed,
        model=JALUR,
        durasi=durasi,
        perangkat=a.perangkat,
        out=out,
    )

    print("\nDurasi   :", round(durasi, 1), "detik")
    print("Metrics  :", out / "metrics.json")
    print("STATUS   : BERHASIL")


if __name__ == "__main__":
    main()
