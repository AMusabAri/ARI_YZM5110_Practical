"""Demo, kayıtlı E3/E4 skorlarıyla aynı sonucu vermeli."""

import base64
import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("demo", Path(__file__).resolve().parents[1] / "scripts" / "18_demo.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


@pytest.fixture(scope="module")
def demo():
    return d.Demo()


def picture(example):
    return Image.open(io.BytesIO(base64.b64decode(example["image"].split(",", 1)[1]))).convert("RGB")


def test_clean_examples_match_saved_dev_scores(demo):
    dev, _ = d.e.load("dev")
    saved = np.load(d.e.DATA / "processed" / "e3_dev_scores.npz")
    ids = dev["image_id"].tolist()
    for (key, _), example in zip(d.EXAMPLES, demo.examples):
        out = demo.predict(example["text"], picture(example))
        i = ids.index(key)
        assert abs(out["risk"] - saved["D5"][0][i]) < 0.01
        assert np.allclose(list(out["probabilities"].values()), saved["base"][i], atol=0.01)


def test_blur_matches_saved_features(demo):
    corrupt = np.load(d.e.DATA / "features" / "corrupt_dev.npz")
    example = demo.examples[0]
    i = corrupt["image_id"].tolist().index(d.EXAMPLES[0][0])
    vector = demo.encode("", d.c.IMAGE["blur_3"](d.c.shorter(picture(example), 448)))["image"]
    assert np.allclose(vector, d.r.unit(corrupt["blur_3"][i:i + 1]), atol=0.02)


def test_missing_input(demo):
    example = demo.examples[0]
    assert demo.predict(example["text"], picture(example), "no_image")["mode"] == "text"
    assert demo.predict(example["text"], picture(example), "no_text")["mode"] == "image"
    with pytest.raises(ValueError):
        demo.predict("", None)
