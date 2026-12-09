"""Jalur Model CNN dari Nol - Dea Amanda (123450006) - Sprint 2.

Konfigurasi akhir terpilih: TinggiAirCNN + Augmentasi Geser Horizontal (<=12%)
+ Jitter Kecerahan + Weight Decay 1e-3 (varian S1_aug_wd) pada protokol data_blok.
Jalankan:
    python models/123450006/run.py --seed 1
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data_blok  # noqa: E402
from src.protokol.pemotong_blok import INDEX_PATH  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"
EPOCH = 35
BATCH = 16
LR = 1e-3
WEIGHT_DECAY = 1e-3


class TinggiAirCNN(nn.Module):
    """Arsitektur CNN ringan dari nol untuk regresi tinggi permukaan air (mm)."""

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.fitur = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((14, 1)),
        )
        self.kepala = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kepala(self.fitur(x)).squeeze(-1)


def _ke_float(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] != 3 and arr.shape[-1] == 3:
        arr = np.transpose(arr, (0, 3, 1, 2))
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.ascontiguousarray(arr, dtype=np.float32)


def _augment_geser(xb: torch.Tensor) -> torch.Tensor:
    k = int(xb.shape[-1] * 0.12)
    out = []
    for im in xb:
        shift = random.randint(-k, k)
        padded = F.pad(im[None], (k, k, 0, 0), mode="replicate")[0]
        shifted = padded[..., k - shift : k - shift + xb.shape[-1]]
        bright = shifted * random.uniform(0.92, 1.08)
        out.append(bright.clamp(0.0, 1.0))
    return torch.stack(out)


def _muat_ids_val() -> np.ndarray:
    with INDEX_PATH.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip().lower() == "val"]
    return np.array([int(r["kondisi_no"]) for r in rows])


def _mae_kondisi(y_true: np.ndarray, y_pred: np.ndarray, ids: np.ndarray) -> float:
    errs = []
    for c in np.unique(ids):
        m = ids == c
        errs.append(abs(float(y_true[m][0]) - float(y_pred[m].mean())))
    return float(np.mean(errs))


def latih_dan_prediksi(seed: int) -> tuple[np.ndarray, float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, x_va, y_va, _, _ = data_blok.muat()
    x_tr = _ke_float(x_tr)
    y_tr = np.asarray(y_tr, dtype=np.float32).reshape(-1)
    x_va = _ke_float(x_va)
    y_va = np.asarray(y_va, dtype=np.float32).reshape(-1)
    ids_val = _muat_ids_val()

    mu_x = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd_x = x_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    mu_y = float(y_tr.mean())
    sd_y = float(y_tr.std() + 1e-6)

    mt = torch.from_numpy(mu_x).to(device)
    st = torch.from_numpy(sd_x).to(device)
    x_va_t = torch.from_numpy((x_va - mu_x) / sd_x).to(device)

    model = TinggiAirCNN(dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss()

    best_mae = float("inf")
    best_pred = None

    for ep in range(1, EPOCH + 1):
        model.train()
        order = np.random.permutation(len(x_tr))
        for i in range(0, len(x_tr), BATCH):
            b = order[i : i + BATCH]
            xb = _augment_geser(torch.from_numpy(x_tr[b])).to(device)
            yb = torch.from_numpy((y_tr[b] - mu_y) / sd_y).to(device)
            opt.zero_grad()
            loss = loss_fn(model((xb - mt) / st), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p_va = model(x_va_t).cpu().numpy() * sd_y + mu_y
        val_mae = float(np.abs(y_va - p_va).mean())
        if val_mae < best_mae:
            best_mae = val_mae
            best_pred = p_va.copy()

    mae_kond = _mae_kondisi(y_va, best_pred, ids_val)
    return best_pred, mae_kond


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="dilarang di Sprint 2")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.final:
        raise ValueError("Jangan menjalankan --final pada Sprint 2; gunakan evaluasi validasi saja.")

    t0 = time.perf_counter()
    pred_val, mae_kond = latih_dan_prediksi(a.seed)
    durasi = time.perf_counter() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))

    hasil = data_blok.simpan_metrik_validasi(
        pred_val=pred_val,
        seed=a.seed,
        model=JALUR,
        durasi=durasi,
        perangkat=a.perangkat,
        out=out,
    )
    hasil["metrik"]["val_mae_kondisi"] = round(mae_kond, 6)
    (out / "metrics.json").write_text(json.dumps(hasil, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
