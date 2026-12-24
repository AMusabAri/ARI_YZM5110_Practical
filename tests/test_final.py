"""Test ölçümünün kilitlerini, istatistik yardımcılarını ve (varsa) kayıtlı test sonucunu denetler."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final", ROOT / "scripts" / "13_final_evaluation.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


def test_holm_matches_hand_calculation():
    adjusted = f.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adjusted == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})


def test_p_value_is_small_only_when_samples_avoid_zero():
    assert f.p_value(np.full(1999, -1.0)) == pytest.approx(0.001)
    assert f.p_value(np.r_[np.full(1000, -1.0), np.full(1000, 1.0)]) == 1.0


def test_second_run_is_refused(tmp_path, monkeypatch):
    done = tmp_path / "test_results.json"
    done.write_text("{}")
    monkeypatch.setattr(f, "OUTPUT", done)
    with pytest.raises(AssertionError, match="zaten"):
        f.check_frozen()


@pytest.mark.skipif(not f.OUTPUT.exists(), reason="test henüz açılmadı")
def test_saved_test_scores_reproduce_main_result():
    path = f.e.DATA / "processed" / "test_scores.npz"
    if not path.exists():
        pytest.skip("yerel veri yok")
    saved, report = np.load(path), json.loads(f.OUTPUT.read_text(encoding="utf-8"))
    wrong = (saved["base"].argmax(1) != saved["y"]).tolist()
    assert len(wrong) == report["posts"] == 2237
    error = {}
    for name in ("D4", "D5"):
        ranked = sorted(range(2237), key=lambda i: saved[name][0][i])[:1790]
        error[name] = sum(wrong[i] for i in ranked) / 1790
        assert error[name] == pytest.approx(report["deferral"]["methods"][name]["selective_error"]["0.2"], abs=1e-4)
    assert error["D5"] - error["D4"] == pytest.approx(report["hypotheses"]["H1"]["difference"], abs=1.1e-4)
