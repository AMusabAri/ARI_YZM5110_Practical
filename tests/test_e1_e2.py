"""E1/E2 protokolünü ve kaydedilen sonuçları denetler. Sonuçların iyi olmasını değil, tutarlılığını sınar."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1_e2", ROOT / "scripts" / "06_train_e1_e2.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
REPORT = json.loads((ROOT / "results" / "e1_e2_dev.json").read_text(encoding="utf-8"))
needs_data = pytest.mark.skipif(not (e.DATA / "features" / "train.npz").exists(), reason="yerel veri yok")


def test_test_split_is_locked():
    with pytest.raises(AssertionError):
        e.load("test")


@needs_data
def test_related_posts_never_cross_folds():
    train, _ = e.load("train")
    assert len(train) == REPORT["train_posts"] == 13001
    y = train["state"].map(e.STATES.index).to_numpy()
    groups = e.groups_of(train)
    for fit, held in e.StratifiedGroupKFold(e.FOLDS, shuffle=True, random_state=13).split(y, y, groups):
        assert not set(groups[fit]) & set(groups[held])


@needs_data
def test_saved_predictions_reproduce_report():
    dev, _ = e.load("dev")
    y = dev["state"].map(e.STATES.index).to_numpy()
    saved = np.load(e.DATA / "processed" / "e1_e2_predictions.npz")
    assert (saved["dev_id"] == dev["image_id"].to_numpy(dtype=str)).all()
    for name, entry in REPORT["models"].items():
        runs = saved[f"dev_{name}"]
        assert np.allclose(runs.sum(axis=2), 1, atol=1e-4)
        assert np.mean([(p.argmax(1) == y).mean() for p in runs]) == pytest.approx(entry["accuracy"]["mean"], abs=1e-4)


def test_bootstrap_f1_matches_sklearn():
    generator = np.random.default_rng(0)
    y, prediction = generator.integers(4, size=500), generator.integers(4, size=500)
    f1, accuracy = e.bootstrap_scores(y, [prediction], [np.arange(500)])
    assert f1[0] == pytest.approx(f1_score(y, prediction, average="macro"))
    assert accuracy[0] == pytest.approx((y == prediction).mean())
