"""Ekspor jalur terpilih (BiGRU S0 - 123450043) ke format ONNX untuk Purwarupa B-min.

    python ekspor_onnx.py

Membungkus normalisasi input (mu_x, sd_x) dan denormalisasi output (mu_y, sd_y)
di dalam graf ONNX sehingga input langsung berupa citra ROI (N, 3, 224, 224)
rentang [0, 1] dan output langsung berupa taksiran tinggi air (mm).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models" / "123450043"))

from run_blok import BATCH, EPOCH, GRURegresi, LR, _ke_float  # noqa: E402
from src.protokol import data_blok  # noqa: E402

OUT_ONNX = ROOT / "results" / "purwarupa" / "model_terpilih.onnx"


class BiGRUOnnxWrapper(nn.Module):
    """Pembungkus inferensi end-to-end: citra [0,1] -> tinggi air (mm)."""

    def __init__(self, core: GRURegresi, mu_x: np.ndarray, sd_x: np.ndarray, mu_y: float, sd_y: float):
        super().__init__()
        self.core = core
        self.register_buffer("mu_x", torch.from_numpy(mu_x.astype(np.float32)))
        self.register_buffer("sd_x", torch.from_numpy(sd_x.astype(np.float32)))
        self.register_buffer("mu_y", torch.tensor(float(mu_y), dtype=torch.float32))
        self.register_buffer("sd_y", torch.tensor(float(sd_y), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.mu_x) / self.sd_x
        return self.core(xn) * self.sd_y + self.mu_y


def main() -> None:
    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    X_tr, y_tr, X_va, y_va, _, _ = data_blok.muat()
    X_tr = _ke_float(X_tr)
    X_va = _ke_float(X_va)
    y_tr = np.asarray(y_tr, dtype=np.float32).reshape(-1)
    y_va = np.asarray(y_va, dtype=np.float32).reshape(-1)

    mu_x = X_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd_x = X_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    mu_y = float(y_tr.mean())
    sd_y = float(y_tr.std() + 1e-6)

    X_tr_n = (X_tr - mu_x) / sd_x
    y_tr_n = (y_tr - mu_y) / sd_y
    X_va_n = (X_va - mu_x) / sd_x

    model = GRURegresi()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()

    best_mae = float("inf")
    best_state = None
    for _ in range(EPOCH):
        model.train()
        idx = np.random.permutation(len(X_tr_n))
        for i in range(0, len(idx), BATCH):
            b = idx[i : i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(torch.from_numpy(X_tr_n[b])), torch.from_numpy(y_tr_n[b]))
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_va = model(torch.from_numpy(X_va_n)).numpy() * sd_y + mu_y
        mae = float(np.abs(y_va - pred_va).mean())
        if mae < best_mae:
            best_mae = mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    wrapper = BiGRUOnnxWrapper(model, mu_x, sd_x, mu_y, sd_y)
    wrapper.eval()

    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.from_numpy(X_va[:1].copy())
    torch.onnx.export(
        wrapper,
        dummy,
        str(OUT_ONNX),
        input_names=["citra_roi"],
        output_names=["tinggi_air_mm"],
        dynamic_axes={"citra_roi": {0: "batch"}, "tinggi_air_mm": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )
    onnx_model = onnx.load(str(OUT_ONNX))
    onnx.checker.check_model(onnx_model)
    kb = OUT_ONNX.stat().st_size / 1024.0
    print(f"ONNX diekspor : {OUT_ONNX.relative_to(ROOT)} ({kb:.2f} KB)")
    print(f"Val MAE (PyTorch): {best_mae:.4f} mm")


if __name__ == "__main__":
    main()
