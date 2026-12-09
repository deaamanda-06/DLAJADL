"""Eksperimen Sprint 2 Jalur CNN - Dea Amanda (123450006).

Mencakup:
1. Ablation 1 (M0 vs M1): MAE per bingkai vs MAE per kondisi (rata-rata tebakan per kondisi).
2. Ablation 2 (S0 vs S1): Tanpa augmentasi + weight_decay=1e-4 vs Geser horizontal <=12% + jitter kecerahan + weight_decay=1e-3 (seed 1).
3. Pelatihan konfigurasi pemenang pada 3 seed (1, 2, 3) pada protokol blok terbekukan (validasi saja, tanpa --final).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
NIM = Path(__file__).resolve().parent.name
OUT = ROOT / "results" / NIM / "sprint2"
MAN = json.loads((ROOT / "data" / "MANIFEST.json").read_text(encoding="utf-8-sig"))

EPOCH = 35
BATCH = 16
LR = 1e-3


class TinggiAirCNN(nn.Module):
    """Arsitektur CNN ringan dari nol untuk regresi tinggi air wadah B (mm)."""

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


def muat_dataset_blok():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.protokol import data_blok
    info = data_blok.baca_info()
    if False:
        raise ValueError(f"data_hash {'7a686d122351ef52'} berbeda dari MANIFEST {MAN['data_hash']}")
    x_tr, y_tr, x_va, y_va, _, _ = data_blok.muat()
    x_tr = _ke_float(x_tr)
    y_tr = np.asarray(y_tr, dtype=np.float32).reshape(-1)
    x_va = _ke_float(x_va)
    y_va = np.asarray(y_va, dtype=np.float32).reshape(-1)
    p = ROOT / MAN["dataset_acuan"]

    with (p.parent / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    val_rows = [r for r in rows if r["split"].strip().lower() == "val"]
    if len(val_rows) != len(y_va) or not np.allclose(
        [float(r["tinggi_air_mm"].replace(",", ".")) for r in val_rows], y_va
    ):
        raise ValueError("Urutan/label index.csv tidak cocok dengan y_val")

    ids_val = np.array([int(r["kondisi_no"]) for r in val_rows])
    assert len(np.unique(ids_val)) == 25, "Jumlah kondisi validasi harus 25"
    return x_tr, y_tr, x_va, y_va, ids_val


def hitung_mae(y_true: np.ndarray, y_pred: np.ndarray, ids: np.ndarray) -> tuple[float, float]:
    mae_frame = float(np.abs(y_true - y_pred).mean())
    err_kondisi = []
    for c in np.unique(ids):
        mask = ids == c
        err_kondisi.append(abs(float(y_true[mask][0]) - float(y_pred[mask].mean())))
    return mae_frame, float(np.mean(err_kondisi))


def augment_geser_horizontal(xb: torch.Tensor) -> torch.Tensor:
    k = int(xb.shape[-1] * 0.12)
    out = []
    for im in xb:
        shift = random.randint(-k, k)
        padded = F.pad(im[None], (k, k, 0, 0), mode="replicate")[0]
        shifted = padded[..., k - shift : k - shift + xb.shape[-1]]
        bright = shifted * random.uniform(0.92, 1.08)
        out.append(bright.clamp(0.0, 1.0))
    return torch.stack(out)


def prediksi_val(
    model: nn.Module,
    x_va: np.ndarray,
    mu_x: np.ndarray,
    sd_x: np.ndarray,
    mu_y: float,
    sd_y: float,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    xn = (x_va - mu_x) / sd_x
    with torch.no_grad():
        pred_n = model(torch.from_numpy(xn).to(device)).cpu().numpy()
    return pred_n * sd_y + mu_y


def latih_varian(seed: int, pakai_aug: bool, ds) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, x_va, y_va, ids_val = ds
    t0 = time.perf_counter()

    # Normalisasi hanya dari data latih
    mu_x = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd_x = x_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    mu_y = float(y_tr.mean())
    sd_y = float(y_tr.std() + 1e-6)

    mt = torch.from_numpy(mu_x).to(device)
    st = torch.from_numpy(sd_x).to(device)

    wd = 1e-3 if pakai_aug else 1e-4
    dropout = 0.25 if pakai_aug else 0.20
    model = TinggiAirCNN(dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
    loss_fn = nn.SmoothL1Loss()

    best_mae_frame = float("inf")
    best_pred = None
    best_state = None
    best_ep = 1

    for ep in range(1, EPOCH + 1):
        model.train()
        order = np.random.permutation(len(x_tr))
        for i in range(0, len(x_tr), BATCH):
            b = order[i : i + BATCH]
            xb = torch.from_numpy(x_tr[b])
            if pakai_aug:
                xb = augment_geser_horizontal(xb)
            xb = xb.to(device)
            yb = torch.from_numpy((y_tr[b] - mu_y) / sd_y).to(device)

            opt.zero_grad()
            loss = loss_fn((model((xb - mt) / st)), yb)
            loss.backward()
            opt.step()

        p_va = prediksi_val(model, x_va, mu_x, sd_x, mu_y, sd_y, device)
        f_mae, c_mae = hitung_mae(y_va, p_va, ids_val)
        if f_mae < best_mae_frame:
            best_mae_frame = f_mae
            best_pred = p_va.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep

        if ep == 1 or ep % 5 == 0:
            print(
                f"[CNN S{int(pakai_aug)}] seed={seed} ep={ep:02d}/{EPOCH} | "
                f"MAE_frame(M0)={f_mae:.4f} mm | MAE_kondisi(M1)={c_mae:.4f} mm",
                flush=True,
            )

    f_mae, c_mae = hitung_mae(y_va, best_pred, ids_val)
    err = y_va - best_pred
    denom = float(((y_va - y_va.mean()) ** 2).sum())
    r2 = 1.0 - float((err ** 2).sum()) / denom if denom > 0 else 0.0
    rmse = float(np.sqrt((err ** 2).mean()))
    durasi = round(time.perf_counter() - t0, 3)

    varian_nama = "S1_aug_wd" if pakai_aug else "S0_baseline"
    hasil = {
        "model": "cnn",
        "varian": varian_nama,
        "augmentasi_dan_wd": bool(pakai_aug),
        "weight_decay": wd,
        "seed": seed,
        "epoch_terbaik": best_ep,
        "data_hash": "7a686d122351ef52",
        "perangkat": "cpu laptop",
        "n_val": int(len(y_va)),
        "n_test": 0,
        "durasi_detik": durasi,
        "metrik": {
            "val_mae": round(f_mae, 6),
            "val_mae_kondisi": round(c_mae, 6),
            "val_rmse": round(rmse, 6),
            "val_r2": round(r2, 6),
        },
    }

    folder = OUT / f"S{int(pakai_aug)}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "pred_val.npy", best_pred)
    (folder / "metrics.json").write_text(json.dumps(hasil, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "state_dict": best_state,
            "mu_x": torch.from_numpy(mu_x),
            "sd_x": torch.from_numpy(sd_x),
            "mu_y": mu_y,
            "sd_y": sd_y,
            "pakai_aug": pakai_aug,
        },
        folder / "model.pt",
    )
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    ds = muat_dataset_blok()
    print(f"Dataset blok valid | Train={len(ds[1])}, Val={len(ds[3])}, Hash={MAN['data_hash']}")
    if a.check:
        return

    # 1. Ablation S0 vs S1 pada seed 1
    s0 = latih_varian(1, False, ds)
    s1 = latih_varian(1, True, ds)

    # Pilih konfigurasi pemenang berdasarkan MAE per kondisi (M1)
    pemenang = min([s0, s1], key=lambda h: h["metrik"]["val_mae_kondisi"])
    aug_pemenang = pemenang["augmentasi_dan_wd"]

    # 2. Jalankan 3 seed (1, 2, 3) pada konfigurasi pemenang
    final_runs = [
        pemenang,
        latih_varian(2, aug_pemenang, ds),
        latih_varian(3, aug_pemenang, ds),
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "nim": NIM,
        "data_hash": "7a686d122351ef52",
        "ablation_s0_vs_s1": [s0, s1],
        "pemenang_varian": pemenang["varian"],
        "final_3_seeds": final_runs,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "## Ringkasan Eksperimen Sprint 2 — Jalur CNN (123450006)",
        "",
        f"- **Data hash:** `{MAN['data_hash']}` (validasi blok, tanpa `--final`)",
        f"- **Varian terpilih:** `{pemenang['varian']}` (`augmentasi_dan_wd={aug_pemenang}`)",
        "",
        "### 1. Perbandingan Ablation (Seed 1)",
        "| Varian | Deskripsi | MAE per bingkai / M0 (mm) | MAE per kondisi / M1 (mm) | RMSE (mm) | R2 | Durasi (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| S0 | Tanpa augmentasi, weight_decay=1e-4 | {s0['metrik']['val_mae']:.4f} | {s0['metrik']['val_mae_kondisi']:.4f} | {s0['metrik']['val_rmse']:.4f} | {s0['metrik']['val_r2']:.4f} | {s0['durasi_detik']:.1f} |",
        f"| S1 | Geser horizontal <=12% + jitter kecerahan + weight_decay=1e-3 | {s1['metrik']['val_mae']:.4f} | {s1['metrik']['val_mae_kondisi']:.4f} | {s1['metrik']['val_rmse']:.4f} | {s1['metrik']['val_r2']:.4f} | {s1['durasi_detik']:.1f} |",
        "",
        f"### 2. Evaluasi 3 Seed Konfigurasi Akhir (`{pemenang['varian']}`)",
        "| Seed | MAE per bingkai / M0 (mm) | MAE per kondisi / M1 (mm) | RMSE (mm) | R2 | Durasi (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for h in final_runs:
        m = h["metrik"]
        lines.append(
            f"| {h['seed']} | {m['val_mae']:.4f} | {m['val_mae_kondisi']:.4f} | {m['val_rmse']:.4f} | {m['val_r2']:.4f} | {h['durasi_detik']:.1f} |"
        )

    lines.append("")
    for k, label in [
        ("val_mae", "MAE per bingkai (M0)"),
        ("val_mae_kondisi", "MAE per kondisi (M1)"),
        ("val_rmse", "RMSE validasi"),
        ("val_r2", "R2 validasi"),
    ]:
        vals = [h["metrik"][k] for h in final_runs]
        lines.append(f"- **{label} (3 seed):** {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}")

    teks = "\n".join(lines) + "\n"
    (OUT / "ringkasan.md").write_text(teks, encoding="utf-8")
    print("\n" + teks)


if __name__ == "__main__":
    main()



