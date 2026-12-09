"""Sprint 2 - Transformer Encoder (trf) Tim 02.

Menjalankan:
1. Ablation 1 (M0: MAE per bingkai vs M1: MAE per kondisi)
2. Ablation 2 (S0: Tanpa augmentasi vs S1: Geser horizontal <=12% + kecerahan +-10%) pada seed 1
3. Konfigurasi pemenang dengan 3 seed (seed 1, 2, 3) -> rerata +- simpangan baku
4. Menyimpan results/123450047/metrics.json dengan data_hash resmi Tim 02

Jalankan dari akar repositori:
    python models/123450047/run_sprint2.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common.evaluate import metrik_regresi
from src.protokol import data_blok as data
from src.protokol.pemotong_blok import INDEX_PATH

# Impor arsitektur & helper dari run.py (kapasitas model tetap kecil sesuai arahan)
_spec = importlib.util.spec_from_file_location(
    "trf_lama", Path(__file__).with_name("run.py")
)
trf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trf)

NIM = trf.NIM
JALUR = trf.JALUR
PATCH_SIZE = 16
EPOCH = 30
BATCH_SIZE = trf.BATCH_SIZE


def muat_kondisi_split(split_nama: str) -> np.ndarray:
    """Membaca array kondisi_no dari index.csv sesuai urutan split."""
    with INDEX_PATH.open(encoding="utf-8") as f:
        kondisi = [
            int(r["kondisi_no"])
            for r in csv.DictReader(f)
            if r["split"] == split_nama
        ]
    return np.asarray(kondisi, dtype=np.int32)


def hitung_mae_per_kondisi(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    kondisi_ids: np.ndarray,
) -> tuple[float, int]:
    """M1: Rata-rata tebakan bingkai per kondisi -> satu angka, lalu MAE antar-kondisi."""
    unik = np.unique(kondisi_ids)
    true_kondisi = np.array(
        [y_true[kondisi_ids == k].mean() for k in unik], dtype=np.float32
    )
    pred_kondisi = np.array(
        [y_pred[kondisi_ids == k].mean() for k in unik], dtype=np.float32
    )
    mae_m1 = float(np.mean(np.abs(true_kondisi - pred_kondisi)))
    return mae_m1, int(len(unik))


def augmentasi_batch(
    xb: torch.Tensor,
    max_shift_ratio: float = 0.12,
    brightness_jitter: float = 0.10,
) -> torch.Tensor:
    """S1: Geser horizontal acak (<= 12% lebar ROI) + sedikit variasi kecerahan (+-10%).

    Input xb diasumsikan berada pada rentang [0, 1] dengan bentuk (B, C, H, W).
    """
    b, c, h, w = xb.shape
    max_shift = max(1, int(round(w * max_shift_ratio)))

    # Pad horizontal dengan mode replicate agar tepi wadah tidak terpotong melingkar
    xb_pad = F.pad(xb, (max_shift, max_shift, 0, 0), mode="replicate")
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=xb.device)

    hasil = torch.empty_like(xb)
    for i in range(b):
        mulai_x = max_shift + int(shifts[i].item())
        hasil[i] = xb_pad[i, :, :, mulai_x : mulai_x + w]

    # Variasi kecerahan ringan per citra
    faktor_cahaya = torch.empty((b, 1, 1, 1), device=xb.device).uniform_(
        1.0 - brightness_jitter, 1.0 + brightness_jitter
    )
    hasil = torch.clamp(hasil * faktor_cahaya, 0.0, 1.0)
    return hasil


def prediksi(model: torch.nn.Module, X_norm: np.ndarray, y_mean: float, y_std: float, batch: int = 32) -> np.ndarray:
    """Prediksi validasi dalam satuan mm."""
    model.eval()
    hasil = []
    with torch.no_grad():
        for awal in range(0, len(X_norm), batch):
            xb = torch.from_numpy(X_norm[awal : awal + batch])
            hasil.append(model(xb).cpu().numpy())
    p = np.concatenate(hasil).reshape(-1) * y_std + y_mean
    return p.astype(np.float32)


def jalankan_satu_run(
    seed: int,
    augment: bool,
    epochs: int = EPOCH,
    max_shift_ratio: float = 0.12,
    brightness_jitter: float = 0.10,
) -> dict:
    """Melatih model Transformer kecil dan mengevaluasi M0 (bingkai) & M1 (kondisi) pada val."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    if data.TUGAS != "regresi":
        raise ValueError("TUGAS harus regresi.")

    # Memuat train & val saja (test set tetap tertutup di Sprint 2)
    Xtr_raw, ytr, Xva_raw, yva, _, _ = data.muat()
    Xtr_raw = trf.ke_nchw(Xtr_raw, "Xtr")
    Xva_raw = trf.ke_nchw(Xva_raw, "Xva")
    ytr = np.asarray(ytr, dtype=np.float32).reshape(-1)
    yva = np.asarray(yva, dtype=np.float32).reshape(-1)

    kondisi_val = muat_kondisi_split("val")
    assert len(kondisi_val) == len(yva), "Jumlah baris kondisi_val tidak cocok dengan y_val."

    # Statistik normalisasi kanal hanya dihitung dari data latih
    ch_mean = Xtr_raw.mean(axis=(0, 2, 3), keepdims=True)
    ch_std = np.where(
        Xtr_raw.std(axis=(0, 2, 3), keepdims=True) < 1e-6,
        1.0,
        Xtr_raw.std(axis=(0, 2, 3), keepdims=True),
    )

    Xva_norm = np.ascontiguousarray((Xva_raw - ch_mean) / ch_std, dtype=np.float32)
    mean_t = torch.from_numpy(ch_mean.astype(np.float32))
    std_t = torch.from_numpy(ch_std.astype(np.float32))

    y_mean = float(ytr.mean())
    y_std = float(ytr.std()) if float(ytr.std()) >= 1e-6 else 1.0
    ytr_scaled = (ytr - y_mean) / y_std

    model = trf.PatchTransformerRegressor(
        in_channels=Xtr_raw.shape[1],
        patch_size=PATCH_SIZE,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trf.LEARNING_RATE,
        weight_decay=trf.WEIGHT_DECAY,
    )

    terbaik_m0 = float("inf")
    pred_terbaik = None
    epoch_terbaik = 0

    for ep in range(1, epochs + 1):
        model.train()
        urutan = np.random.permutation(len(Xtr_raw))

        for awal in range(0, len(Xtr_raw), BATCH_SIZE):
            idx = urutan[awal : awal + BATCH_SIZE]
            xb_raw = torch.from_numpy(Xtr_raw[idx])
            yb = torch.from_numpy(ytr_scaled[idx])

            if augment:
                xb_raw = augmentasi_batch(
                    xb_raw,
                    max_shift_ratio=max_shift_ratio,
                    brightness_jitter=brightness_jitter,
                )

            xb = (xb_raw - mean_t) / std_t

            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        p_val = prediksi(model, Xva_norm, y_mean, y_std)
        if not np.isfinite(p_val).all():
            raise ValueError("Prediksi validasi mengandung NaN atau Inf.")

        mae_m0 = float(np.abs(yva - p_val).mean())
        if mae_m0 < terbaik_m0:
            terbaik_m0 = mae_m0
            pred_terbaik = p_val.copy()
            epoch_terbaik = ep

    durasi = time.time() - t0
    m_reg = metrik_regresi(yva, pred_terbaik)
    mae_m1, n_kondisi_val = hitung_mae_per_kondisi(yva, pred_terbaik, kondisi_val)

    return {
        "seed": int(seed),
        "augment": bool(augment),
        "epoch_terbaik": int(epoch_terbaik),
        "val_mae_m0": round(float(m_reg["mae"]), 6),
        "val_mae_m1_kondisi": round(float(mae_m1), 6),
        "val_rmse": round(float(m_reg["rmse"]), 6),
        "val_r2": round(float(m_reg["r2"]), 6),
        "n_val_frame": int(len(yva)),
        "n_val_kondisi": int(n_kondisi_val),
        "durasi_detik": round(float(durasi), 2),
        "pred_val": pred_terbaik,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--epochs", type=int, default=EPOCH)
    ap.add_argument("--shift", type=float, default=0.12, help="Rasio geser horizontal maks (default 0.12 = 12%%)")
    ap.add_argument("--brightness", type=float, default=0.10, help="Jitter kecerahan (default 0.10 = +-10%%)")
    args = ap.parse_args()

    info = data.baca_info()
    out_dir = AKAR / "results" / NIM
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print(f"SPRINT 2 TRANSFORMER ({JALUR}) | NIM: {NIM} | data_hash: {info['data_hash']}")
    print("=" * 68)

    # ------------------------------------------------------------------
    # TAHAP 1: ABLATION (1 SEED = 1) -> S0 vs S1 dan M0 vs M1
    # ------------------------------------------------------------------
    print("\n[1/2] MENJALANKAN ABLATION (SEED = 1)...")
    hasil_s0 = jalankan_satu_run(seed=1, augment=False, epochs=args.epochs)
    hasil_s1 = jalankan_satu_run(
        seed=1,
        augment=True,
        epochs=args.epochs,
        max_shift_ratio=args.shift,
        brightness_jitter=args.brightness,
    )

    print("\n--- TABEL ABLATION (SEED 1) ---")
    print(f"S0 (Tanpa Augmentasi)      | M0 (Bingkai): {hasil_s0['val_mae_m0']:.4f} mm | M1 (Kondisi): {hasil_s0['val_mae_m1_kondisi']:.4f} mm | RMSE: {hasil_s0['val_rmse']:.4f} | R2: {hasil_s0['val_r2']:.4f}")
    print(f"S1 (Geser <={int(args.shift*100)}% + Cahaya) | M0 (Bingkai): {hasil_s1['val_mae_m0']:.4f} mm | M1 (Kondisi): {hasil_s1['val_mae_m1_kondisi']:.4f} mm | RMSE: {hasil_s1['val_rmse']:.4f} | R2: {hasil_s1['val_r2']:.4f}")

    # Pilih pemenang berdasarkan MAE kondisi (M1) lalu MAE bingkai (M0)
    skor_s0 = (hasil_s0["val_mae_m1_kondisi"], hasil_s0["val_mae_m0"])
    skor_s1 = (hasil_s1["val_mae_m1_kondisi"], hasil_s1["val_mae_m0"])
    pemenang_augment = skor_s1 < skor_s0
    nama_pemenang = (
        f"S1 (Augmentasi geser <={int(args.shift*100)}% + kecerahan +-{int(args.brightness*100)}%)"
        if pemenang_augment
        else "S0 (Tanpa augmentasi)"
    )
    print(f"\nKonfigurasi pemenang ablation: {nama_pemenang}")

    # ------------------------------------------------------------------
    # TAHAP 2: KONFIGURASI AKHIR DENGAN 3 SEED (SEED 1, 2, 3)
    # ------------------------------------------------------------------
    print("\n[2/2] MENJALANKAN KONFIGURASI AKHIR (SEED 1, 2, 3)...")
    hasil_3_seed = []
    for s in [1, 2, 3]:
        if s == 1:
            res = hasil_s1 if pemenang_augment else hasil_s0
        else:
            res = jalankan_satu_run(
                seed=s,
                augment=pemenang_augment,
                epochs=args.epochs,
                max_shift_ratio=args.shift,
                brightness_jitter=args.brightness,
            )
        hasil_3_seed.append(res)
        print(
            f"Seed {s} | M0 (Bingkai): {res['val_mae_m0']:.4f} mm | "
            f"M1 (Kondisi): {res['val_mae_m1_kondisi']:.4f} mm | "
            f"RMSE: {res['val_rmse']:.4f} | R2: {res['val_r2']:.4f} | "
            f"Durasi: {res['durasi_detik']:.1f}s"
        )

    def mean_std(key: str) -> tuple[float, float]:
        vals = np.array([r[key] for r in hasil_3_seed], dtype=np.float64)
        return round(float(vals.mean()), 6), round(float(vals.std(ddof=1)), 6)

    m0_mean, m0_std = mean_std("val_mae_m0")
    m1_mean, m1_std = mean_std("val_mae_m1_kondisi")
    rmse_mean, rmse_std = mean_std("val_rmse")
    r2_mean, r2_std = mean_std("val_r2")
    total_durasi = round(sum(r["durasi_detik"] for r in hasil_3_seed), 1)

    print("\n--- RINGKASAN 3 SEED (RERATA +- SIMPANGAN BAKU) ---")
    print(f"MAE Validasi M0 (per bingkai) : {m0_mean:.4f} +- {m0_std:.4f} mm")
    print(f"MAE Validasi M1 (per kondisi) : {m1_mean:.4f} +- {m1_std:.4f} mm")
    print(f"RMSE Validasi                 : {rmse_mean:.4f} +- {rmse_std:.4f} mm")
    print(f"R2 Validasi                   : {r2_mean:.4f} +- {r2_std:.4f}")

    # Simpan pred_val.npy (dari seed 1 konfigurasi akhir) & panggil evaluator resmi
    seed1_final = hasil_3_seed[0]
    np.save(out_dir / "pred_val.npy", seed1_final["pred_val"])

    metrik_dasar = data.simpan_metrik_validasi(
        pred_val=seed1_final["pred_val"],
        seed=1,
        model=JALUR,
        durasi=total_durasi,
        perangkat=args.perangkat,
        out=out_dir,
    )

    # Perkaya metrics.json dengan hasil ablation & 3 seed tanpa merusak skema dasar
    metrik_dasar["metrik"]["val_mae_m0_bingkai"] = seed1_final["val_mae_m0"]
    metrik_dasar["metrik"]["val_mae_m1_kondisi"] = seed1_final["val_mae_m1_kondisi"]
    metrik_dasar["metrik"]["val_mae_m0_mean_3seed"] = m0_mean
    metrik_dasar["metrik"]["val_mae_m0_std_3seed"] = m0_std
    metrik_dasar["metrik"]["val_mae_m1_mean_3seed"] = m1_mean
    metrik_dasar["metrik"]["val_mae_m1_std_3seed"] = m1_std
    metrik_dasar["konfigurasi_akhir"] = nama_pemenang
    metrik_dasar["ablation_seed1"] = {
        "S0_tanpa_augmentasi": {
            k: v for k, v in hasil_s0.items() if k != "pred_val"
        },
        "S1_augmentasi_geser_horizontal": {
            k: v for k, v in hasil_s1.items() if k != "pred_val"
        },
    }
    metrik_dasar["hasil_3_seed"] = [
        {k: v for k, v in r.items() if k != "pred_val"} for r in hasil_3_seed
    ]
    metrik_dasar["ringkasan_3_seed"] = {
        "val_mae_m0_bingkai": {"mean": m0_mean, "std": m0_std},
        "val_mae_m1_kondisi": {"mean": m1_mean, "std": m1_std},
        "val_rmse": {"mean": rmse_mean, "std": rmse_std},
        "val_r2": {"mean": r2_mean, "std": r2_std},
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(metrik_dasar, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nTersimpan valid di: {out_dir / 'metrics.json'}")
    print(f"Verifikasi data_hash: {metrik_dasar['data_hash']} == {info['data_hash']}")


if __name__ == "__main__":
    main()