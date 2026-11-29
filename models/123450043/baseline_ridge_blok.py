"""Pembanding alternatif non-DL Tim 02.

Ridge Regression pada fitur piksel grayscale dan profil
kecerahan per baris, menggunakan dataset acuan berbasis blok.

Pemilihan alpha dilakukan dengan GroupKFold pada data train.
Data validation hanya digunakan untuk evaluasi akhir.
Data test tidak digunakan.

Jalankan dari akar repository:
    python models/123450043/baseline_ridge_blok.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data_blok as data

SEED = 1
POOL = 8
N_SPLITS = 5

EXPECTED_HASH = "417c70ad079cdb5a"

INDEX_PATH = (
    AKAR / "data" / "cropped_blok_mm" / "index.csv"
)

OUT = (
    AKAR / "results" / "baseline" / "ridge_blok_mm"
)


def ekstrak_fitur(X):
    X = np.asarray(X, dtype=np.float32)

    assert X.ndim == 4
    assert X.shape[1:] == (3, 224, 224)
    assert np.isfinite(X).all()

    if X.max() > 1.5:
        X = X / 255.0

    assert X.min() >= 0
    assert X.max() <= 1

    # Pertahankan definisi fitur Ridge sebelumnya.
    gray = X.mean(axis=1)

    n = len(gray)

    kecil = gray.reshape(
        n, 28, POOL, 28, POOL
    ).mean(axis=(2, 4))

    profil = gray.mean(axis=2)

    F = np.concatenate(
        [kecil.reshape(n, -1), profil],
        axis=1,
    )

    assert F.shape == (n, 1008)
    assert np.isfinite(F).all()

    return F


def baca_grup_train(ytr, info):
    with INDEX_PATH.open(encoding="utf-8") as f:
        rows = [
            {
                "kondisi_no": int(r["kondisi_no"]),
                "blok": int(r["blok"]),
                "split": r["split"],
                "berkas": r["berkas"],
                "tinggi_air_mm": float(r["tinggi_air_mm"]),
            }
            for r in csv.DictReader(f)
        ]

    # Pastikan index sesuai identitas dataset.
    assert data.sha256(
        data.canonical(rows)
    ) == info["index_sha256"]

    train = [
        r for r in rows
        if r["split"] == "train"
    ]

    groups = np.asarray(
        [r["kondisi_no"] for r in train],
        dtype=np.int64,
    )

    labels_index = np.asarray(
        [r["tinggi_air_mm"] for r in train],
        dtype=np.float32,
    )

    assert len(groups) == len(ytr)
    assert np.array_equal(labels_index, ytr)
    assert len(np.unique(groups)) == 25
    assert {r["blok"] for r in train} == {1}

    return groups


def main():
    t0 = time.time()

    info = data.baca_info()

    assert info["data_hash"] == EXPECTED_HASH
    assert info["satuan_target"] == "mm"

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()

    assert Xte is None
    assert yte is None

    assert Xtr.shape == (125, 3, 224, 224)
    assert Xva.shape == (123, 3, 224, 224)
    assert ytr.shape == (125,)
    assert yva.shape == (123,)

    groups = baca_grup_train(ytr, info)

    Ftr = ekstrak_fitur(Xtr)
    Fva = ekstrak_fitur(Xva)

    print("=" * 60)
    print("PEMBANDING ALTERNATIF RIDGE TIM 02")
    print("=" * 60)

    print("Data hash :", info["data_hash"])
    print("Satuan    : mm")
    print("Train     :", len(ytr))
    print("Validation:", len(yva))
    print("Test      : tidak digunakan")
    print("Fitur     :", Ftr.shape[1])
    print("Grup train:", len(np.unique(groups)))

    cv = GroupKFold(n_splits=N_SPLITS)

    print("\nVERIFIKASI CROSS-VALIDATION")
    print("-" * 60)

    for fold, (i_tr, i_va) in enumerate(
        cv.split(Ftr, ytr, groups),
        start=1,
    ):
        g_tr = set(groups[i_tr])
        g_va = set(groups[i_va])

        overlap = g_tr.intersection(g_va)

        assert not overlap

        print(
            f"Fold {fold}: "
            f"train={len(i_tr)} "
            f"val={len(i_va)} "
            f"overlap={len(overlap)}"
        )

    pipeline = make_pipeline(
        StandardScaler(),
        Ridge(solver="svd"),
    )

    alphas = np.logspace(0, 5, 11)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"ridge__alpha": alphas},
        scoring="neg_mean_absolute_error",
        cv=cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )

    # Pemilihan parameter hanya menggunakan train.
    search.fit(
        Ftr,
        ytr.astype(np.float64),
        groups=groups,
    )

    pred_val = search.predict(Fva)

    assert pred_val.shape == yva.shape
    assert np.isfinite(pred_val).all()

    mae = float(
        np.abs(yva - pred_val).mean()
    )

    mae_mean = float(
        np.abs(yva - ytr.mean()).mean()
    )

    mae_median = float(
        np.abs(yva - np.median(ytr)).mean()
    )

    alpha = float(
        search.best_params_["ridge__alpha"]
    )

    cv_mae = float(-search.best_score_)

    durasi = time.time() - t0

    print("\nHASIL RIDGE")
    print("-" * 60)

    print("Alpha terbaik:", alpha)
    print("CV MAE train :", cv_mae, "mm")
    print("MAE Ridge    :", mae, "mm")
    print("MAE mean     :", mae_mean, "mm")
    print("MAE median   :", mae_median, "mm")

    print(
        "Rentang prediksi:",
        pred_val.min(),
        "-",
        pred_val.max(),
        "mm",
    )

    print(
        "Std prediksi:",
        pred_val.std(),
        "mm",
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        OUT / "pred_val.npy",
        pred_val,
    )

    detail = {
        "metode": "Ridge Regression",
        "data_hash": info["data_hash"],
        "satuan_target": "mm",
        "jumlah_fitur": int(Ftr.shape[1]),
        "jumlah_train": len(ytr),
        "jumlah_validation": len(yva),
        "jumlah_grup_train": len(np.unique(groups)),
        "cross_validation": "GroupKFold",
        "n_splits": N_SPLITS,
        "scoring": "neg_mean_absolute_error",
        "alpha_terpilih": alpha,
        "cv_mae_train_mm": cv_mae,
        "mae_tebak_mean_mm": mae_mean,
        "mae_tebak_median_mm": mae_median,
        "rentang_prediksi_mm": [
            float(pred_val.min()),
            float(pred_val.max()),
        ],
        "std_prediksi_mm": float(pred_val.std()),
        "cv_results": [
            {
                "alpha": float(a),
                "mean_mae_mm": float(-s),
                "std_mae_mm": float(sd),
            }
            for a, s, sd in zip(
                search.cv_results_["param_ridge__alpha"],
                search.cv_results_["mean_test_score"],
                search.cv_results_["std_test_score"],
            )
        ],
        "test_digunakan": False,
    }

    (OUT / "detail_eksperimen.json").write_text(
        json.dumps(detail, indent=2) + "\n",
        encoding="utf-8",
    )

    data.simpan_metrik_validasi(
        pred_val=pred_val,
        seed=SEED,
        model="baseline",
        durasi=durasi,
        perangkat="cpu laptop",
        out=OUT,
    )

    print("\n" + "=" * 60)
    print("BASELINE RIDGE SELESAI")
    print("=" * 60)
    print("Durasi :", round(durasi, 2), "detik")
    print("Metrics:", OUT / "metrics.json")
    print("STATUS : BERHASIL")


if __name__ == "__main__":
    main()
