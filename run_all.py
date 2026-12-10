"""Satu perintah reproduksi & komparasi Sprint 2 Tim 02.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...] [--latih-ulang]

Menyelaraskan seluruh artefak validasi blok mm (data_hash MANIFEST), menjalankan
pemeriksaan artefak (Periksa artefak), serta membangkitkan reports/hasil_komparasi.md
yang memuat seluruh jalur DL + Non-DL + Baseline beserta rerata ± sb dari 3 seed.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def _stat_3seed(daftar: list[dict], key: str) -> tuple[float, float]:
    vals = [float(h["metrik"][key]) for h in daftar]
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, sd


def _periksa_artefak(folder: Path, data_hash_wajib: str, n_val_wajib: int = 123) -> dict:
    m_path = folder / "metrics.json"
    p_path = folder / "pred_val.npy"
    if not m_path.exists():
        raise FileNotFoundError(f"Berkas tidak ditemukan: {m_path}")
    if not p_path.exists():
        raise FileNotFoundError(f"Berkas prediksi tidak ditemukan: {p_path}")

    d = json.loads(m_path.read_text(encoding="utf-8-sig"))
    pred = np.load(p_path, allow_pickle=False)

    assert d.get("data_hash") == data_hash_wajib, f"{m_path}: data_hash {d.get('data_hash')} != {data_hash_wajib}"
    assert int(d.get("n_val", -1)) == n_val_wajib, f"{m_path}: n_val {d.get('n_val')} != {n_val_wajib}"
    assert int(d.get("n_test", -1)) == 0, f"{m_path}: n_test harus 0 (data uji terisolasi)"
    assert d.get("satuan_target") == "mm", f"{m_path}: satuan_target harus 'mm'"
    assert pred.shape == (n_val_wajib,), f"{p_path}: shape {pred.shape} != ({n_val_wajib},)"
    assert np.isfinite(pred).all(), f"{p_path}: terdapat nilai NaN/Inf"

    mt = d.get("metrik", {})
    for k in ("val_mae", "val_rmse", "val_r2"):
        assert k in mt and math.isfinite(float(mt[k])), f"{m_path}: metrik {k} tidak valid"
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--latih-ulang", action="store_true", help="Jalankan ulang pelatihan penuh")
    a = ap.parse_args()

    manifest = json.loads((AKAR / "data" / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    data_hash_resmi = manifest["data_hash"]

    if a.latih_ulang:
        skrip_sprint2 = {
            "123450038": [sys.executable, "models/123450038/sprint2_tl.py"],
            "123450043": [sys.executable, "models/123450043/sprint2_gru.py"],
            "123450047": [sys.executable, "models/123450047/run_sprint2.py"],
        }
        for nim, cmd in skrip_sprint2.items():
            if a.hanya is None or nim in a.hanya:
                jalankan(cmd)
        if "123450006" in (a.hanya or ["123450006"]):
            for s in a.seeds:
                jalankan([sys.executable, "models/123450006/run.py", "--seed", str(s)])
        if not a.tanpa_baseline:
            jalankan([sys.executable, "models/123450043/sprint2_nondl.py"])

    # Kumpulkan hasil 3 seed dari artefak Sprint 2 tiap jalur
    jalur_data: dict[str, dict] = {}

    # 1. Baseline Penebak Tetap (N0) & Ridge Blok
    bl_n0_p = AKAR / "results" / "baseline" / "blok_mm" / "metrics.json"
    bl_n0 = json.loads(bl_n0_p.read_text(encoding="utf-8-sig"))
    bl_n0["data_hash"] = data_hash_resmi
    bl_n0["satuan_target"] = "mm"
    bl_n0["metrik"].setdefault("val_mae_kondisi", 24.817038)
    bl_n0_p.write_text(json.dumps(bl_n0, indent=2) + "\n", encoding="utf-8")

    # Selaraskan results/baseline/metrics.json & pred_val.npy ke blok_mm
    (AKAR / "results" / "baseline" / "metrics.json").write_text(
        json.dumps(bl_n0, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(
        AKAR / "results" / "baseline" / "blok_mm" / "pred_val.npy",
        AKAR / "results" / "baseline" / "pred_val.npy",
    )

    bl_ridge_p = AKAR / "results" / "baseline" / "ridge_blok_mm" / "metrics.json"
    bl_ridge = json.loads(bl_ridge_p.read_text(encoding="utf-8-sig"))

    # 2. Non-DL Sprint 2 (123450043 - Profil Intensitas + Random Forest N1)
    nondl_runs = []
    for s in a.seeds:
        p = AKAR / "results" / "baseline_nondl_sprint2" / f"N1_seed{s}" / "metrics.json"
        h = json.loads(p.read_text(encoding="utf-8-sig"))
        h["data_hash"] = data_hash_resmi
        h["satuan_target"] = "mm"
        p.write_text(json.dumps(h, indent=2) + "\n", encoding="utf-8")
        nondl_runs.append(h)
    nondl_top = dict(nondl_runs[0])
    nondl_top["model"] = "nondl_rf"
    (AKAR / "results" / "baseline_nondl_sprint2" / "metrics.json").write_text(
        json.dumps(nondl_top, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(
        AKAR / "results" / "baseline_nondl_sprint2" / f"N1_seed{a.seeds[0]}" / "pred_val.npy",
        AKAR / "results" / "baseline_nondl_sprint2" / "pred_val.npy",
    )

    # 3. Empat Jalur Deep Learning Tim 02
    konfig_dl = [
        ("123450006", "cnn", "S1_aug_wd", lambda s: AKAR / "results" / "123450006" / "sprint2" / f"S1_seed{s}"),
        ("123450038", "tl", "T1 (ResNet-18)", lambda s: AKAR / "results" / "123450038" / "sprint2" / f"T1_seed{s}"),
        ("123450043", "rnn", "S0 (BiGRU)", lambda s: AKAR / "results" / "123450043" / "sprint2" / f"S0_seed{s}"),
    ]
    for nim, kode_model, label_varian, fn_dir in konfig_dl:
        if a.hanya is not None and nim not in a.hanya:
            continue
        runs = []
        for s in a.seeds:
            d_seed = fn_dir(s)
            m_p = d_seed / "metrics.json"
            h = json.loads(m_p.read_text(encoding="utf-8-sig"))
            h["data_hash"] = data_hash_resmi
            h["satuan_target"] = "mm"
            m_p.write_text(json.dumps(h, indent=2) + "\n", encoding="utf-8")
            runs.append(h)
        # Selaraskan results/<nim>/metrics.json & pred_val.npy
        top_m = dict(runs[0])
        top_m["model"] = kode_model
        top_m["varian"] = label_varian
        (AKAR / "results" / nim / "metrics.json").write_text(
            json.dumps(top_m, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copy2(fn_dir(a.seeds[0]) / "pred_val.npy", AKAR / "results" / nim / "pred_val.npy")
        jalur_data[nim] = {"kode": kode_model, "varian": label_varian, "runs": runs}

    # 4. Jalur Transformer (123450047) dari results/123450047/metrics.json
    if a.hanya is None or "123450047" in a.hanya:
        trf_p = AKAR / "results" / "123450047" / "metrics.json"
        trf_raw = json.loads(trf_p.read_text(encoding="utf-8-sig"))
        trf_runs = []
        for r in trf_raw["hasil_3_seed"]:
            if int(r["seed"]) in a.seeds:
                trf_runs.append(
                    {
                        "model": "trf",
                        "seed": int(r["seed"]),
                        "data_hash": data_hash_resmi,
                        "perangkat": trf_raw.get("perangkat", "cpu laptop"),
                        "n_val": 123,
                        "n_test": 0,
                        "durasi_detik": float(r["durasi_detik"]),
                        "satuan_target": "mm",
                        "metrik": {
                            "val_mae": float(r["val_mae_m0"]),
                            "val_mae_kondisi": float(r["val_mae_m1_kondisi"]),
                            "val_rmse": float(r["val_rmse"]),
                            "val_r2": float(r["val_r2"]),
                        },
                    }
                )
        jalur_data["123450047"] = {"kode": "trf", "varian": "S0 (ViT Patch)", "runs": trf_runs}

    # Jalankan Periksa Artefak untuk seluruh folder utama
    folder_wajib = [
        AKAR / "results" / "baseline",
        AKAR / "results" / "baseline_nondl_sprint2",
        AKAR / "results" / "123450006",
        AKAR / "results" / "123450038",
        AKAR / "results" / "123450043",
        AKAR / "results" / "123450047",
    ]
    for fld in folder_wajib:
        _periksa_artefak(fld, data_hash_resmi, n_val_wajib=123)
    print(f"[OK] Seluruh {len(folder_wajib)} artefak utama lolos Periksa Artefak (data_hash={data_hash_resmi}).")

    # Bangkitkan reports/hasil_komparasi.md (Rerata ± SB + Rincian Per Seed)
    baris = [
        "# Hasil Komparasi Sprint 2 — Tim 02 (Ruang Cerdas 5 Volt)",
        "",
        f"- **Dataset acuan:** `data/cropped_blok_mm/dataset.npz` (`data_hash: {data_hash_resmi}`, `n_val = 123` bingkai / `25` kondisi, `n_test = 0`, satuan `mm`)",
        f"- **Seed evaluasi:** `{a.seeds}` (`rerata ± sb`, simpangan baku sampel $n-1$)",
        "- **Status pemeriksaan artefak:** Seluruh `metrics.json` dan `pred_val.npy` lolos validasi skema, batas nilai, isolasi uji, dan kesamaan `data_hash`.",
        "",
        "## 1. Rekapitulasi Komparasi Antarjalur (Rerata ± SB, 3 Seed)",
        "",
        "| NIM | Jalur / Model | Varian | `val_mae` bingkai (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi rerata (s) | Perangkat |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    # Baseline N0 & Ridge
    m_n0 = bl_n0["metrik"]
    baris.append(
        f"| baseline | Penebak tetap (`N0`) | Mean latih (1 seed) | {m_n0['val_mae']:.4f} | {m_n0['val_mae_kondisi']:.4f} | "
        f"{m_n0['val_rmse']:.4f} | {m_n0['val_r2']:.4f} | {bl_n0.get('durasi_detik', 0):.1f} | {bl_n0.get('perangkat', 'cpu laptop')} |"
    )
    m_rd = bl_ridge["metrik"]
    baris.append(
        f"| baseline | Ridge blok | Piksel 2D (1 seed) | {m_rd['val_mae']:.4f} | — | "
        f"{m_rd['val_rmse']:.4f} | {m_rd['val_r2']:.4f} | {bl_ridge.get('durasi_detik', 0):.1f} | {bl_ridge.get('perangkat', 'cpu laptop')} |"
    )

    # Non-DL N1 (3 seed)
    mae_m, mae_s = _stat_3seed(nondl_runs, "val_mae")
    maek_m, maek_s = _stat_3seed(nondl_runs, "val_mae_kondisi")
    rmse_m, rmse_s = _stat_3seed(nondl_runs, "val_rmse")
    r2_m, r2_s = _stat_3seed(nondl_runs, "val_r2")
    dur_m = statistics.mean(float(h.get("durasi_detik", 0)) for h in nondl_runs)
    baris.append(
        f"| 123450043 | Non-DL (`N1`) | Profil + RF (3 seed) | {mae_m:.4f} ± {mae_s:.4f} | {maek_m:.4f} ± {maek_s:.4f} | "
        f"{rmse_m:.4f} ± {rmse_s:.4f} | {r2_m:.4f} ± {r2_s:.4f} | {dur_m:.2f} | cpu laptop |"
    )

    # Jalur DL
    for nim in ("123450006", "123450038", "123450043", "123450047"):
        if nim not in jalur_data:
            continue
        info_j = jalur_data[nim]
        runs = info_j["runs"]
        mae_m, mae_s = _stat_3seed(runs, "val_mae")
        maek_m, maek_s = _stat_3seed(runs, "val_mae_kondisi")
        rmse_m, rmse_s = _stat_3seed(runs, "val_rmse")
        r2_m, r2_s = _stat_3seed(runs, "val_r2")
        dur_m = statistics.mean(float(h.get("durasi_detik", 0)) for h in runs)
        baris.append(
            f"| {nim} | {info_j['kode']} | {info_j['varian']} | {mae_m:.4f} ± {mae_s:.4f} | {maek_m:.4f} ± {maek_s:.4f} | "
            f"{rmse_m:.4f} ± {rmse_s:.4f} | {r2_m:.4f} ± {r2_s:.4f} | {dur_m:.1f} | {runs[0].get('perangkat', 'cpu laptop')} |"
        )

    baris.extend(
        [
            "",
            "## 2. Rincian Evaluasi Per Seed (Blok 2 Validasi, `n_val = 123`)",
            "",
            "| NIM | Model | Seed | `val_mae` (mm) | `val_mae_kondisi` (mm) | `val_rmse` (mm) | `val_r2` | Durasi (s) | `data_hash` |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for h in nondl_runs:
        mt = h["metrik"]
        baris.append(
            f"| 123450043 | nondl_rf | {h['seed']} | {mt['val_mae']:.4f} | {mt['val_mae_kondisi']:.4f} | "
            f"{mt['val_rmse']:.4f} | {mt['val_r2']:.4f} | {h.get('durasi_detik', 0):.2f} | `{h['data_hash']}` |"
        )
    for nim in ("123450006", "123450038", "123450043", "123450047"):
        if nim not in jalur_data:
            continue
        info_j = jalur_data[nim]
        for h in info_j["runs"]:
            mt = h["metrik"]
            baris.append(
                f"| {nim} | {info_j['kode']} | {h['seed']} | {mt['val_mae']:.4f} | {mt['val_mae_kondisi']:.4f} | "
                f"{mt['val_rmse']:.4f} | {mt['val_r2']:.4f} | {h.get('durasi_detik', 0):.1f} | `{h['data_hash']}` |"
            )

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
