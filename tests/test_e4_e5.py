"""E4 ve E5 kurulumunu ve kayıtlı sonuçların iç tutarlılığını denetler. Hipotezlerin tutmasını sınamaz."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e4", ROOT / "scripts" / "09_run_e4.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
E4 = json.loads((ROOT / "results" / "e4_dev.json").read_text(encoding="utf-8"))
E5 = json.loads((ROOT / "results" / "e5_dev.json").read_text(encoding="utf-8"))
needs_data = pytest.mark.skipif(not (m.e.DATA / "features" / "corrupt_dev.npz").exists(), reason="yerel veri yok")


@needs_data
@pytest.mark.parametrize("same_event", [True, False])
def test_swapped_image_is_a_different_image_from_the_right_event(same_event):
    frame = m.e.load("dev")[0].iloc[:300].reset_index(drop=True)
    d = m.donors(frame, same_event)
    assert (frame["sha256"].to_numpy() != frame["sha256"].to_numpy()[d]).all()
    assert ((frame["event"].to_numpy() == frame["event"].to_numpy()[d]) == same_event).all()


@needs_data
def test_resizing_alone_barely_moves_vectors_but_blur_does():
    dev, x = m.e.load("dev")
    saved = np.load(m.e.DATA / "features" / "corrupt_dev.npz")
    position = {k: i for i, k in enumerate(dev["image_id"])}
    clean = x["image"][[position[k] for k in saved["image_id"]]]
    cosine = {k: float(np.mean((clean * m.unit(saved[k])).sum(axis=1) / 512)) for k in ("resized", "blur_1", "blur_2", "blur_3")}
    assert cosine["resized"] > 0.97
    assert cosine["resized"] > cosine["blur_1"] > cosine["blur_2"] > cosine["blur_3"]


def test_clean_condition_defers_about_twenty_percent():
    for name in ("D4", "D5"):
        assert E4["conditions"]["clean"][name]["deferral_rate_fixed_threshold"] == pytest.approx(0.2, abs=0.02)


def test_every_event_was_held_out_once():
    assert len(E5["events"]) == 7
    assert E5["splits_used"] == ["train", "dev"]
    assert sum(v["posts"] for v in E5["events"].values()) == 13001 + 2165
