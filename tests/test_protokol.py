import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

import numpy as np
import pytest

from src.protokol import data_blok

OUT_DIR = AKAR / "data" / "cropped_blok_mm"
INDEX = OUT_DIR / "index.csv"
MANIFEST = AKAR / "data" / "MANIFEST.json"
SESI = AKAR / "data" / "sesi-20261116-095756"

HASH_RESMI_SPRINT2 = "417c70ad079cdb5a"


@pytest.fixture(scope="module")
def baris():
    with INDEX.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_split(baris, kolom):
    h = defaultdict(set)
    for r in baris:
        h[r["split"]].add(r[kolom])
    return h


def test_subset_latih_val_terisi_dan_uji_tertutup(baris):
    Xtr, ytr, Xva, yva, Xte, yte = data_blok.muat()
    jumlah = defaultdict(int)
    for r in baris:
        jumlah[r["split"]] += 1

    assert len(Xtr) == len(ytr) == jumlah["train"] == 125
    assert len(Xva) == len(yva) == jumlah["val"] == 123
    # Data uji (--final) wajib tetap tertutup saat pemuatan model
    assert Xte is None and yte is None


@pytest.mark.parametrize("kolom", ["kondisi_no", "berkas", "blok"])
def test_tanpa_kebocoran_lintas_split(baris, kolom):
    h = per_split(baris, kolom)
    assert not (h["train"] & h["test"]), f"Kebocoran {kolom} antara train dan test"
    assert not (h["train"] & h["val"]), f"Kebocoran {kolom} antara train dan val"
    assert not (h["val"] & h["test"]), f"Kebocoran {kolom} antara val dan test"


def test_pemisahan_penuh_per_blok(baris):
    h = per_split(baris, "blok")
    assert h["train"] == {"1"}
    assert h["val"] == {"2"}
    assert h["test"] == {"3"}


def test_satuan_label_dalam_mm():
    info = data_blok.baca_info()
    assert info["satuan_target"] == "mm"

    _, ytr, _, yva, _, _ = data_blok.muat()
    y_tv = np.concatenate([ytr, yva])
    assert y_tv.min() >= 0.0
    assert y_tv.max() > 50.0 and y_tv.max() <= 100.0


def test_rentang_piksel_dan_normalisasi_latih_saja():
    Xtr, _, Xva, _, _, _ = data_blok.muat()
    assert 0.0 <= Xtr.min() <= Xtr.max() <= 1.0
    assert 0.0 <= Xva.min() <= Xva.max() <= 1.0

    mu = Xtr.mean(axis=(0, 2, 3), keepdims=True)
    sd = np.maximum(Xtr.std(axis=(0, 2, 3), keepdims=True), 1e-6)
    Xtr_norm = (Xtr - mu) / sd
    Xva_norm = (Xva - mu) / sd

    np.testing.assert_allclose(Xtr_norm.mean(axis=(0, 2, 3)), 0.0, atol=1e-5)
    assert np.isfinite(Xva_norm).all()


def test_buang_1_detik_pertama(baris):
    waktu = {}
    with (SESI / "kamera_index.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            waktu[r["berkas"]] = float(r["t_host"])
    with (SESI / "label.csv").open(encoding="utf-8") as f:
        t_selesai = {int(r["no"]): float(r["t_selesai_host"]) for r in csv.DictReader(f)}
    for r in baris:
        assert waktu[r["berkas"]] - t_selesai[int(r["kondisi_no"])] >= 1.0


def test_konsistensi_data_hash_manifest():
    info = data_blok.baca_info()
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert info["data_hash"] == HASH_RESMI_SPRINT2
    assert manifest_data["data_hash"] == HASH_RESMI_SPRINT2