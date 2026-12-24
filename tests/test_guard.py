"""Girdi güvenlik denetiminin kurulumunu ve kayıtlı kararını denetler. Denetimin başarılı olmasını sınamaz."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name[:2], ROOT / "scripts" / name)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_blur_lowers_sharpness_and_contrast_does_not():
    s = module("11_image_sharpness.py")
    noise = np.random.default_rng(0).integers(0, 256, (448, 448, 3))
    sharp, _ = s.sharpness(Image.fromarray(noise.astype(np.uint8)))
    pale, _ = s.sharpness(Image.fromarray((noise // 4 + 96).astype(np.uint8)))
    blurred, _ = s.sharpness(s.c.IMAGE["blur_3"](Image.fromarray(noise.astype(np.uint8))))
    assert blurred < 0.1 * sharp
    assert pale == pytest.approx(sharp, rel=0.05)


def test_flagged_posts_are_deferred_first():
    g = module("12_run_guard.py")
    signals = {"sharp": np.array([0.0, 1, 1, 1, 1]), "sim": np.array([1.0, 1, 1, 1, 0])}
    limit = {"sharp": 0.5, "sim": 0.5}
    flagged = g.flags(signals, limit, ("sharp", "sim"))
    assert flagged.tolist() == [True, False, False, False, True]
    score = g.order_score(np.array([0.1, 0.9, 0.2, 0.3, 0.1]), flagged)
    assert sorted(g.m.kept(score, 0.4).tolist()) == [1, 2, 3]


def test_saved_decision_follows_the_prewritten_rule():
    r = json.loads((ROOT / "results" / "guard_dev.json").read_text(encoding="utf-8"))
    entry = r["rates"]["0.05"]
    assert r["split"] == "dev" and r["primary_rate"] == 0.05
    assert r["decision"]["clean_price_ok"] == (entry["clean_dev"]["guard_minus_D5"]["difference"] <= 0.01)
    assert r["decision"]["stream_gain_ok"] == (entry["stream"]["guard"]["error_minus_D5_ci95"][1] < 0)
    assert r["decision"]["accepted"] == (r["decision"]["clean_price_ok"] and r["decision"]["stream_gain_ok"])
