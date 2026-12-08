"""Eksperimen Sprint 2 Jalur Transfer Learning (123450038 - Hanna Gresia Sinaga).

Melakukan penyempurnaan dari temuan Sprint 1 (menghilangkan normalisasi ganda,
penyelarasan loss ke SmoothL1Loss, dan unfreeze bertahap layer3+layer4),
menjalankan 2 ablation (T0 -> T1 -> T2) dengan 1 seed, lalu menjalankan 3 seed
(1, 2, 3) pada konfigurasi akhir terbaik.

Hanya mengevaluasi data validation (Blok 2); data test (Blok 3) tidak disentuh.
"""
from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.protokol import data_blok  # noqa: E402

OUT = ROOT / "results" / "123450038" / "sprint2"
BLOK_OUT = ROOT / "results" / "123450038" / "blok_mm"
MAN = json.loads((ROOT / "data" / "MANIFEST.json").read_text(encoding="utf-8-sig"))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]

EPOCHS = 20
BATCH_SIZE = 16


def _muat_data():
    info = data_blok.baca_info()
    if info["data_hash"] != MAN["data_hash"]:
        raise ValueError(f"data_hash ({info['data_hash']}) berbeda dari MANIFEST ({MAN['data_hash']})")
    X_tr, y_tr, X_va, y_va, _, _ = data_blok.muat()
    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32).reshape(-1)
    X_va = np.asarray(X_va, dtype=np.float32)
    y_va = np.asarray(y_va, dtype=np.float32).reshape(-1)

    if X_tr.max() > 1.5:
        X_tr = X_tr / 255.0
        X_va = X_va / 255.0

    idx_path = (ROOT / MAN["dataset_acuan"]).parent / "index.csv"
    with idx_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["split"].strip().lower() in ("val", "validation", "validasi")
        ]
    if len(rows) != len(y_va):
        raise ValueError(f"Jumlah baris index val ({len(rows)}) != y_val ({len(y_va)})")
    cond_ids = np.array([r["kondisi_no"] for r in rows])
    return X_tr, y_tr, X_va, y_va, cond_ids


def _hitung_metrik(y: np.ndarray, p: np.ndarray, cond_ids: np.ndarray) -> dict[str, float]:
    y = y.astype(np.float64).ravel()
    p = p.astype(np.float64).ravel()
    e = y - p
    ss_tot = float(((y - y.mean()) ** 2).sum())
    rmse = float(np.sqrt((e ** 2).mean()))
    mae_frame = float(np.abs(e).mean())
    r2 = float(1.0 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0

    cond_errs = []
    for c in np.unique(cond_ids):
        mask = cond_ids == c
        cond_errs.append(abs(float(y[mask][0]) - float(p[mask].mean())))
    mae_kondisi = float(np.mean(cond_errs))
    return {
        "val_rmse": round(rmse, 6),
        "val_mae": round(mae_frame, 6),
        "val_mae_kondisi": round(mae_kondisi, 6),
        "val_r2": round(r2, 6),
    }


def _buat_model(unfreeze_layer3: bool) -> nn.Module:
    try:
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        m = models.resnet18(weights=None)
    trainable = ("layer3", "layer4", "fc") if unfreeze_layer3 else ("layer4", "fc")
    for name, param in m.named_parameters():
        if not name.startswith(trainable):
            param.requires_grad = False
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, 1))
    return m


def _latih_satu(varian: str, seed: int, ds) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    X_tr, y_tr, X_va, y_va, cond_ids = ds
    Xtr_t = torch.from_numpy((X_tr - IMAGENET_MEAN) / IMAGENET_STD)
    ytr_t = torch.from_numpy(y_tr)
    Xva_t = torch.from_numpy((X_va - IMAGENET_MEAN) / IMAGENET_STD)

    unfreeze_layer3 = varian == "T2"
    use_smooth_l1 = varian in ("T1", "T2")

    model = _buat_model(unfreeze_layer3=unfreeze_layer3)
    if unfreeze_layer3:
        backbone_params = [
            p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc")
        ]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc")]
        opt = torch.optim.AdamW(
            [{"params": backbone_params, "lr": 5e-4}, {"params": head_params, "lr": 1e-3}],
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=1e-3, weight_decay=1e-4
        )

    loss_fn = nn.SmoothL1Loss(beta=2.0) if use_smooth_l1 else nn.MSELoss()

    t0 = time.perf_counter()
    best_mae = float("inf")
    best_pred = None
    for _ in range(EPOCHS):
        model.train()
        order = np.random.permutation(len(Xtr_t))
        for i in range(0, len(order), BATCH_SIZE):
            b = order[i : i + BATCH_SIZE]
            opt.zero_grad()
            pred = torch.nn.functional.softplus(model(Xtr_t[b]).squeeze(-1))
            loss = loss_fn(pred, ytr_t[b])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p_val = torch.nn.functional.softplus(model(Xva_t).squeeze(-1)).numpy()
        mae = float(np.abs(y_va - p_val).mean())
        if mae < best_mae:
            best_mae = mae
            best_pred = p_val.copy()

    durasi = round(time.perf_counter() - t0, 3)
    metrik = _hitung_metrik(y_va, best_pred, cond_ids)

    run_dir = OUT / f"{varian}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "pred_val.npy", np.asarray(best_pred, dtype=np.float32))
    payload = {
        "metrik": metrik,
        "seed": seed,
        "varian": varian,
        "data_hash": MAN["data_hash"],
        "perangkat": "cpu laptop",
        "model": "tl",
        "n_val": int(len(y_va)),
        "n_test": 0,
        "durasi_detik": durasi,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[{varian} seed={seed}] val_mae={metrik['val_mae']:.4f} | "
        f"val_mae_kondisi={metrik['val_mae_kondisi']:.4f} | "
        f"val_rmse={metrik['val_rmse']:.4f} | val_r2={metrik['val_r2']:.4f} | {durasi:.1f}s"
    )
    return payload


def main() -> None:
    ds = _muat_data()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Ablation (1 seed): T0 (MSE, layer4+fc), T1 (SmoothL1, layer4+fc), T2 (SmoothL1, layer3+layer4+fc)
    ablation = []
    for v in ("T0", "T1", "T2"):
        ablation.append(_latih_satu(v, seed=1, ds=ds))

    terbaik = min(ablation, key=lambda r: r["metrik"]["val_mae_kondisi"])
    v_akhir = terbaik["varian"]
    print(f"Varian terpilih: {v_akhir} (val_mae_kondisi={terbaik['metrik']['val_mae_kondisi']:.4f})")

    # 2. Tiga seed (1, 2, 3) pada konfigurasi akhir
    hasil_3seed = [terbaik]
    for s in (2, 3):
        hasil_3seed.append(_latih_satu(v_akhir, seed=s, ds=ds))

    # Salin seed 1 konfigurasi akhir ke results/123450038/blok_mm/
    BLOK_OUT.mkdir(parents=True, exist_ok=True)
    src_dir = OUT / f"{v_akhir}_seed1"
    (BLOK_OUT / "metrics.json").write_text((src_dir / "metrics.json").read_text("utf-8"), "utf-8")
    (BLOK_OUT / "pred_val.npy").write_bytes((src_dir / "pred_val.npy").read_bytes())

    maes = [r["metrik"]["val_mae"] for r in hasil_3seed]
    maes_k = [r["metrik"]["val_mae_kondisi"] for r in hasil_3seed]
    rmses = [r["metrik"]["val_rmse"] for r in hasil_3seed]
    r2s = [r["metrik"]["val_r2"] for r in hasil_3seed]

    summary = {
        "nim": "123450038",
        "model": "tl (ResNet-18)",
        "data_hash": MAN["data_hash"],
        "varian_terpilih": v_akhir,
        "ablation": ablation,
        "konfigurasi_akhir_3seed": hasil_3seed,
        "ringkasan_3seed": {
            "val_mae_mean": round(float(np.mean(maes)), 6),
            "val_mae_sd": round(float(np.std(maes, ddof=1)), 6),
            "val_mae_kondisi_mean": round(float(np.mean(maes_k)), 6),
            "val_mae_kondisi_sd": round(float(np.std(maes_k, ddof=1)), 6),
            "val_rmse_mean": round(float(np.mean(rmses)), 6),
            "val_rmse_sd": round(float(np.std(rmses, ddof=1)), 6),
            "val_r2_mean": round(float(np.mean(r2s)), 6),
            "val_r2_sd": round(float(np.std(r2s, ddof=1)), 6),
        },
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Ringkasan 3 seed:", summary["ringkasan_3seed"])


if __name__ == "__main__":
    main()
