"""Görsel tekrar taramasını denetler. Önce 02 ve 03 numaralı betikler çalıştırılmalıdır."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

REPORT = json.loads((Path(__file__).resolve().parents[1] / "results" / "image_duplicates.json").read_text(encoding="utf-8"))
PROCESSED = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data")) / "processed"


def test_all_images_were_read():
    assert REPORT["images"] == 18082
    assert REPORT["unreadable"] == 0


@pytest.mark.skipif(not (PROCESSED / "image_hashes.csv").exists(), reason="yerel veri yok")
def test_no_identical_file_crosses_splits_after_exclusion():
    images = pd.read_csv(PROCESSED / "image_hashes.csv", dtype=str)
    excluded = set(pd.read_csv(PROCESSED / "image_exclusions.csv", dtype=str)["image_id"])
    kept = images[~images["image_id"].isin(excluded)]
    files = {s: set(g["sha256"]) for s, g in kept.groupby("split")}
    assert not files["train"] & (files["dev"] | files["test"])
    assert not files["dev"] & files["test"]
    assert (kept["split"] == "test").sum() == 2237  # test kümesinden kayıt çıkarılmaz
