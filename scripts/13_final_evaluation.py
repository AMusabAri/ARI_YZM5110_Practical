"""Sabitlenmiş sistemi E1-E4 için ölçer. `--split dev` provadır; `--split test` yalnızca bir kez çalışır.

Test çalışması; kod, plan ve geliştirme sonuçları `pre-test` git etiketiyle aynı değilse veya
results/test_results.json zaten varsa başlamaz. Burada hiçbir ayar seçilmez: ayarlar geliştirme
sonuç dosyalarından, sabit eşikler temiz geliştirme kümesinden gelir.

Kullanım: python scripts/13_final_evaluation.py [--split dev]
"""

import argparse
import importlib.util
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e4", ROOT / "scripts" / "09_run_e4.py")
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
m, e = r.m, r.e
OUTPUT = ROOT / "results" / "test_results.json"
FROZEN = ["scripts", "requirements.txt", "ozgunluk-beyani-ve-deney-plani.md", "results"]


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def check_frozen() -> str:
    assert not OUTPUT.exists(), "Test kümesi zaten ölçüldü"
    tag = git("rev-parse", "--verify", "pre-test^{commit}")
    assert tag.returncode == 0, "pre-test etiketi yok"
    assert git("diff", "--quiet", "pre-test", "--", *FROZEN).returncode == 0, "Dosyalar pre-test etiketinden farklı"
    assert not git("ls-files", "--others", "--exclude-standard", "--", *FROZEN).stdout.strip(), "İzlenmeyen dosya var"
    return tag.stdout.strip()


def start_worker(split):
    e.start_worker()
    e.STATE["dev_x"] = e.load(split, allow_test=True)[1]


def final_job(job):  # alt süreçler yalnızca bu dosyadaki adları bulabilir
    return e.final_job(job)


def fit_e1_e2(split, y_train, n):
    jobs = []
    for name, s in read("e1_e2_dev.json")["settings"].items():
        family, inputs, label = name.split("_", 2)
        setting = tuple(s["setting"]) if family == "mlp" else s["setting"]
        jobs += [(family, inputs, label, setting, seed, s["epochs"]) for seed in (e.SEEDS if family == "mlp" else e.SEEDS[:1])]
    fitted = {}
    with ProcessPoolExecutor(max_workers=4, initializer=start_worker, initargs=(split,)) as pool:
        for job, p in pool.map(final_job, jobs):
            fitted.setdefault(job[:3], []).append(p)
    prior = np.bincount(y_train, minlength=4) / len(y_train)
    return {"majority": [np.tile(prior, (n, 1))],
            "independent_product": [e.product(fitted["lr", "text", "text_info"][0], fitted["lr", "image", "image_info"][0])],
            **{f"{f}_{i}": fitted[f, i, "state"] for f in ("lr", "mlp") for i in e.INPUTS}}


def deferral_scores(system, base, columns):
    """E3'teki tüm devretme yöntemleri; modüller sabit ayarlarla eğitim OOF hatalarından kurulur."""
    t, _ = m.temperature(system.oof, system.y)
    calibrated = m.temperature(base, np.zeros(len(base), dtype=int))[1](t)  # yalnızca ölçekleme; sıcaklık eğitimden
    scores = {"D1": [-calibrated.max(axis=1)], "D2": [m.entropy(calibrated)], "D3": [columns["js_heads"]]}
    settings = read("e3_dev.json")["gates"]
    for name, groups in m.GATES.items():
        setting = settings[name]["setting"]
        scores[name] = [m.make_gate(setting, seed).fit(m.matrix(system.columns, groups), system.wrong).predict_proba(
            m.matrix(columns, groups))[:, 1] for seed in (e.SEEDS if setting[0] == "gbm" else e.SEEDS[:1])]
    return scores


def p_value(samples) -> float:
    """İki yönlü bootstrap p değeri."""
    samples = np.asarray(samples)
    return min(1.0, 2 * (1 + min((samples <= 0).sum(), (samples >= 0).sum())) / (len(samples) + 1))


def holm(p: dict) -> dict:
    adjusted, running = {}, 0.0
    for i, name in enumerate(sorted(p, key=p.get)):
        running = max(running, min(1.0, (len(p) - i) * p[name]))
        adjusted[name] = running
    return adjusted


def hypotheses(e12, e3, e4) -> dict:
    """Planın 5. bölümündeki destek koşulları."""
    _, differences, f1 = e12
    _, comparisons, h3, samples = e3
    _, changes, draws = e4

    h1 = comparisons["D5 - D4"]["0.2"]
    h1b = comparisons["D5 - D6_only_R_states"]["0.2"]
    h2 = {k: differences[f"mlp_joint - mlp_{k}"]["macro_f1"] for k in ("text", "image")}
    change = np.mean([v for (n, name), v in changes.items() if n == "D5" and name not in ("clean", "resized")], axis=0)
    h4_samples = [change[d].mean() for d in draws]
    h4 = {"difference": round(float(change.mean()), 4), "ci95": m.interval(h4_samples)}
    p = {"H1b": p_value(samples["D5"]["risk"][0.2] - samples["D6_only_R_states"]["risk"][0.2]),
         "H2": max(p_value(f1["mlp_joint"][0] - f1[f"mlp_{k}"][0]) for k in ("text", "image")),
         "H3": p_value(samples["D5"]["gap"] - samples["D4"]["gap"]),
         "H4": p_value(h4_samples)}
    adjusted = holm(p)
    direction = {"H1b": h1b["ci95"][1] < 0, "H2": all(v["ci95"][0] > 0 for v in h2.values()),
                 "H3": h3["ci95"][1] < 0, "H4": h4["ci95"][0] > 0}
    result = {"H1": {**h1, "supported": bool(h1["difference"] <= -0.01 and h1["ci95"][1] < 0)}}
    for name, estimate in (("H1b", h1b), ("H2", h2), ("H3", h3), ("H4", h4)):
        result[name] = {"estimate": estimate, "p": round(p[name], 4), "p_holm": round(adjusted[name], 4),
                        "supported": bool(direction[name] and adjusted[name] < 0.05)}
    return result


def largest_gap(a, b) -> float:
    """b'nin a'da da bulunan tüm sayılarındaki en büyük mutlak fark."""
    if isinstance(b, dict):
        return max((largest_gap(a[k], v) for k, v in b.items() if k in a), default=0.0)
    if isinstance(b, list):
        return max(map(largest_gap, a, b), default=0.0)
    return abs(a - b) if isinstance(b, (int, float)) and a is not None else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    split = parser.parse_args().split
    commit = check_frozen() if split == "test" else None

    system = r.System()
    dev, dev_x = e.load("dev")
    clean_dev = system(dev_x["text"], dev_x["image"])[1]
    thresholds = {n: float(np.sort(s)[len(s) - round(0.2 * len(s))]) for n, s in clean_dev.items()}

    frame, x = e.load(split, allow_test=True)
    assert len(frame) == {"dev": 2165, "test": 2237}[split]
    y = frame["state"].map(e.STATES.index).to_numpy()
    base, columns, _ = system.features(x["text"], x["image"])

    models = fit_e1_e2(split, system.y, len(y))
    models["final_base"] = [base]
    e12 = e.analyse(frame, y, models)
    scores = deferral_scores(system, base, columns)
    e3 = m.analyse(frame, y, base, scores)
    e4 = r.stress(system, frame, x, y, np.load(e.DATA / "features" / f"corrupt_{split}.npz"), thresholds)
    fixed = {n: {"deferral_rate": round(float((scores[n][0] >= t).mean()), 4),
                 "automatic_error": round(float((base.argmax(1) != y)[scores[n][0] < t].mean()), 4)}
             for n, t in thresholds.items()}

    report = {"split": split, "commit": commit, "posts": len(y),
              "disagreements": int((frame["text_info"] != frame["image_info"]).sum()),
              "hypotheses": hypotheses(e12, e3, e4), "models": e12[0], "differences": e12[1],
              "deferral": {"methods": e3[0], "comparisons": e3[1], "fixed_dev_threshold": fixed}, "stress": e4[0]}
    if split == "test":
        np.savez(e.DATA / "processed" / "test_scores.npz", image_id=frame["image_id"].to_numpy(dtype=str), y=y, base=base,
                 **{f"model_{k}": np.stack(v) for k, v in models.items()}, **{k: np.stack(v) for k, v in scores.items()})
        OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        gaps = {"E1-E2": max(largest_gap(report["models"], read("e1_e2_dev.json")["models"]),
                             largest_gap(report["differences"], read("e1_e2_dev.json")["dev_differences"])),
                "E3": max(largest_gap(e3[0], read("e3_dev.json")["methods"]), largest_gap(e3[1], read("e3_dev.json")["comparisons"])),
                "E4": max(largest_gap(e4[0][k], read("e4_dev.json")[k]) for k in ("conditions", "swap_detection_auroc", "missing"))}
        print("prova: kayıtlı geliştirme sonuçlarından en büyük fark", gaps)
    print(json.dumps(report["hypotheses"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
