"""Validasi artefak RNN dan baseline berbasis blok untuk Issue #18."""

import json
import math
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data_blok
from src.common.evaluate import metrik_regresi


def wajib(kondisi, pesan):
    if not kondisi:
        raise ValueError(pesan)


def periksa(folder, model, y_val, data_hash):
    folder = AKAR / folder

    metrics = json.loads(
        (folder / "metrics.json").read_text(
            encoding="utf-8"
        )
    )

    pred = np.load(
        folder / "pred_val.npy",
        allow_pickle=False,
    )

    print("\n" + "=" * 60)
    print("VALIDASI ARTEFAK:", model.upper())
    print("=" * 60)

    wajib(
        type(metrics["seed"]) is int
        and metrics["seed"] == 1,
        "Seed tidak sesuai",
    )

    wajib(
        metrics["model"] == model,
        "Identitas model tidak sesuai",
    )

    wajib(
        metrics["data_hash"] == data_hash,
        "Data hash tidak sesuai",
    )

    wajib(
        metrics["satuan_target"] == "mm",
        "Satuan target tidak sesuai",
    )

    wajib(
        type(metrics["n_val"]) is int
        and metrics["n_val"] == len(y_val) == 123,
        "Jumlah data validasi tidak sesuai",
    )

    wajib(
        type(metrics["n_test"]) is int
        and metrics["n_test"] == 0,
        "Data test tidak boleh dievaluasi",
    )

    wajib(
        isinstance(metrics["perangkat"], str)
        and bool(metrics["perangkat"].strip()),
        "Informasi perangkat tidak valid",
    )

    durasi = metrics["durasi_detik"]

    wajib(
        type(durasi) in (int, float)
        and math.isfinite(durasi)
        and durasi >= 0,
        "Durasi tidak valid",
    )

    wajib(
        pred.shape == y_val.shape == (123,),
        "Shape prediksi tidak sesuai",
    )

    wajib(
        np.isfinite(pred).all()
        and np.isfinite(y_val).all(),
        "Prediksi atau label tidak finite",
    )

    wajib(
        set(metrics["metrik"]) == {
            "val_mae",
            "val_rmse",
            "val_r2",
        },
        "Struktur metrik tidak sesuai",
    )

    hitung = metrik_regresi(y_val, pred)

    for nama, nilai in hitung.items():
        key = f"val_{nama}"
        tersimpan = metrics["metrik"][key]

        wajib(
            type(tersimpan) in (int, float)
            and math.isfinite(tersimpan)
            and math.isfinite(nilai),
            f"{key} tidak valid",
        )

        if nama in ("mae", "rmse"):
            wajib(
                tersimpan >= 0,
                f"{key} tidak boleh negatif",
            )

        cocok = math.isclose(
            tersimpan,
            round(float(nilai), 6),
            rel_tol=0,
            abs_tol=1e-6,
        )

        status = "MATCH" if cocok else "MISMATCH"

        print(
            f"{key}: "
            f"tersimpan={tersimpan:.6f} | "
            f"hitung_ulang={nilai:.6f} | "
            f"{status}"
        )

        wajib(cocok, f"Metrik berbeda: {key}")

    print("Seed              :", metrics["seed"])
    print("Data hash         :", data_hash)
    print("Validation        :", metrics["n_val"])
    print("Shape prediksi    :", pred.shape)
    print("Satuan            :", metrics["satuan_target"])
    print("Struktur JSON     : PASS")
    print("Kesesuaian hash   : PASS")
    print("Konsistensi metrik: PASS")
    print("STATUS            : BERHASIL")

    return hitung


def main():
    manifest = json.loads(
        (AKAR / "data/MANIFEST.json").read_text(
            encoding="utf-8"
        )
    )

    info = data_blok.baca_info()

    _, ytr, _, yva, Xte, yte = data_blok.muat()

    data_hash = info["data_hash"]

    wajib(
        data_hash == manifest["data_hash"],
        "Hash dataset berbeda dari MANIFEST",
    )

    wajib(
        len(ytr) == 125 and len(yva) == 123,
        "Ukuran dataset tidak sesuai",
    )

    wajib(
        Xte is None and yte is None,
        "Data test tidak terisolasi",
    )

    rnn = periksa(
        "results/123450043/blok_mm",
        "rnn",
        yva,
        data_hash,
    )

    baseline = periksa(
        "results/baseline/blok_mm",
        "baseline",
        yva,
        data_hash,
    )

    print("\n" + "=" * 60)
    print("KOMPARASI DATASET ACUAN")
    print("=" * 60)

    print(f"MAE RNN      : {rnn['mae']:.6f} mm")
    print(f"MAE Baseline : {baseline['mae']:.6f} mm")

    if baseline["mae"] > 0:
        penurunan = (
            (baseline["mae"] - rnn["mae"])
            / baseline["mae"]
            * 100
        )

        print(f"Penurunan MAE: {penurunan:.2f}%")

    print("STATUS AKHIR : SELURUH PEMERIKSAAN LOLOS")


if __name__ == "__main__":
    main()
