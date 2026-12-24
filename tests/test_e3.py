"""E3 protokolünü ve kaydedilen sonuçları denetler. Hipotezin tutmasını sınamaz."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e3", ROOT / "scripts" / "07_run_e3.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
REPORT = json.loads((ROOT / "results" / "e3_dev.json").read_text(encoding="utf-8"))
BASE = json.loads((ROOT / "results" / "base_model.json").read_text(encoding="utf-8"))
SCORES = m.e.DATA / "processed" / "e3_dev_scores.npz"


def test_riskiest_posts_are_deferred_first():
    score, wrong = np.array([0.9, 0.1, 0.5, 0.2, 0.3]), np.array([1, 0, 1, 0, 0])
    assert set(m.kept(score, 0.4)) == {1, 3, 4}
    assert m.risk(score, wrong, 0.4) == 0


def test_control_gate_has_no_relation_features():
    assert m.GATES["D4"] == ["C"]
    assert set(m.GATES["D5"]) - set(m.GATES["D4"]) == set(m.RELATIONS)


def test_base_model_followed_the_rule():
    accepted = {float(t): r for t, r in BASE["trials"].items() if r["accepted"]}
    expected = max(accepted, key=lambda t: accepted[t]["oof_macro_f1"]) if accepted else 0.0
    assert BASE["chosen_tau"] == REPORT["base_tau"] == expected


@pytest.mark.skipif(not SCORES.exists(), reason="yerel veri yok")
def test_selective_error_recomputed_with_plain_loops():
    saved = np.load(SCORES)
    wrong = saved["wrong"].tolist()
    for name in ("D1", "D4", "D5"):
        errors = []
        for run in saved[name]:
            ranked = sorted(range(len(wrong)), key=lambda i: run[i])
            automatic = ranked[:len(wrong) - round(0.2 * len(wrong))]
            errors.append(sum(wrong[i] for i in automatic) / len(automatic))
        assert sum(errors) / len(errors) == pytest.approx(REPORT["methods"][name]["selective_error"]["0.2"], abs=1e-4)
