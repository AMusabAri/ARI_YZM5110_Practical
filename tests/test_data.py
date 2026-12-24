"""Deney planındaki veri sayılarını denetler. Önce scripts/01_prepare_data.py çalıştırılmalıdır."""

import json
from pathlib import Path

import pytest

AUDIT = json.loads((Path(__file__).resolve().parents[1] / "results" / "data_audit.json").read_text(encoding="utf-8"))


def test_every_post_has_separate_labels():
    assert AUDIT["posts"] == AUDIT["label_rows"] == 18082
    for key in ("unmatched", "missing_state", "event_mismatch"):
        assert AUDIT[key] == 0, key
    assert AUDIT["image_id_mismatch"] == 1  # bilinen tek kayıt; tweet_id + image_path ile eşleşiyor


@pytest.mark.parametrize("split, expected", [
    ("dev", {"both": 1056, "text_only": 556, "image_only": 108, "neither": 517}),
    ("test", {"both": 1030, "text_only": 582, "image_only": 121, "neither": 504}),
])
def test_heldout_counts_match_plan(split, expected):
    assert AUDIT["state_by_split"][split] == expected


def test_train_counts_match_plan():
    expected = {"both": 6359, "text_only": 3272, "image_only": 700, "neither": 3277}
    assert AUDIT["state_by_split"]["train"] == expected
    assert sum(expected.values()) == 13608


def test_no_tweet_crosses_splits():
    assert set(AUDIT["tweet_overlap"].values()) == {0}
