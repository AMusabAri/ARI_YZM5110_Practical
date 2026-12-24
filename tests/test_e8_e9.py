"""Kaynak ölçümü ve hata analizi çıktılarının tutarlılığını denetler."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))
RESOURCES = json.loads((ROOT / "results" / "resources.json").read_text(encoding="utf-8"))
FAILURES = json.loads((ROOT / "results" / "failure_analysis.json").read_text(encoding="utf-8"))


def test_resource_report_is_consistent():
    assert RESOURCES["trained_parameters"] == {"joint_classifier": 4 * 1025, "unimodal_heads": 2 * 513, "deferral_module": 14}
    for runs in RESOURCES["runs"].values():
        for run in runs:
            assert sum(run["step_median_ms"].values()) == pytest.approx(run["latency_ms"]["median"], rel=0.05)
        medians = [run["latency_ms"]["median"] for run in runs]
        assert max(medians) / min(medians) < 1.15  # ilk ve son tur birbirini doğrulamalı


def test_review_file_holds_ids_and_judgments_only():
    with open(ROOT / "results" / "failure_review.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({r["image_id"] for r in rows}) == 75
    assert set(rows[0]) == {"image_id", "text", "image", "flags"}
    assert sum(FAILURES["blind_review"]["outcome"].values()) == 50


@pytest.mark.skipif(not (DATA / "processed" / "test_scores.npz").exists(), reason="yerel veri yok")
def test_error_counts_recomputed_with_plain_loops():
    saved = np.load(DATA / "processed" / "test_scores.npz")
    guess, truth, risk = saved["base"].argmax(1).tolist(), saved["y"].tolist(), saved["D5"][0].tolist()
    automatic = sorted(range(2237), key=lambda i: risk[i])[:1790]
    assert sum(guess[i] != truth[i] for i in automatic) == FAILURES["automatic_errors"] == 326
    assert sum(guess[i] == 3 and truth[i] != 3 for i in automatic) == FAILURES["missed_informative"]["count"]
    assert sum(guess[i] == 0 and truth[i] == 2 for i in automatic) == FAILURES["errors_by_type"]["image_only -> both"]
