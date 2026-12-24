"""E4: sabitlenmiş sistemin eksik, bozuk ve çelişen girdilerdeki davranışı (geliştirme kümesi).

Hiçbir model veya ayar burada seçilmez. Sabit eşik, temiz geliştirme kümesinin en riskli %20'sini devreden değerdir.
Eksik modalitede sistem, kalan modalitenin tek başlıklı modeline geçer; hedef o modalitenin etiketidir.

Kullanım: python scripts/09_run_e4.py
"""

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e3", ROOT / "scripts" / "07_run_e3.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)
e = m.e
SCALE = np.float32(np.sqrt(512))
METHODS = {"D4": ["C"], "D5": ["C", *m.RELATIONS]}


def unit(x):
    return x.astype(np.float32) / np.linalg.norm(x, axis=1, keepdims=True).astype(np.float32) * SCALE


class System:
    """Eğitim kümesinde yeniden kurulan, E3'teki ile aynı sistem."""

    def __init__(self):
        train, x = e.load("train")
        y = train["state"].map(e.STATES.index).to_numpy()
        saved = np.load(e.DATA / "processed" / "e1_e2_predictions.npz")
        tau = json.loads((ROOT / "results" / "base_model.json").read_text(encoding="utf-8"))["chosen_tau"]
        gates = json.loads((ROOT / "results" / "e3_dev.json").read_text(encoding="utf-8"))["gates"]

        share = np.bincount(y, minlength=4) / len(y)
        weight = share ** -tau
        weight /= (weight * share).sum()

        oof = np.full((len(y), 4), np.nan)
        folds = m.folds_of(y, e.groups_of(train))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            def base(rows):
                return LogisticRegression(C=m.BASE_C / 100, max_iter=300, class_weight=dict(enumerate(weight))).fit(
                    x["joint"][rows], y[rows])

            for fit, held in folds:
                w = np.bincount(y[fit], minlength=4) / len(fit)
                w = w ** -tau / (w ** (1 - tau)).sum()
                oof[held] = LogisticRegression(C=m.BASE_C / 100, max_iter=300, class_weight=dict(enumerate(w))).fit(
                    x["joint"][fit], y[fit]).predict_proba(x["joint"][held])
            self.base = base(np.arange(len(y)))
            self.heads = {k: LogisticRegression(C=0.3 / 100, max_iter=300).fit(
                x[k], (train[f"{k}_info"] == "informative").to_numpy().astype(int)) for k in ("text", "image")}

        similarity = (x["text"] * x["image"]).sum(axis=1) / 512
        self.y, self.oof = y, oof
        columns = m.describe(oof, saved["oof_independent_product"].astype(np.float64), similarity)
        wrong = (oof.argmax(1) != y).astype(int)
        self.columns, self.wrong = columns, wrong
        self.gates = {n: m.make_gate(gates[n]["setting"], e.SEEDS[0]).fit(m.matrix(columns, g), wrong)
                      for n, g in METHODS.items()}

    def head(self, name, x):
        return self.heads[name].predict_proba(x)

    def features(self, text, image):
        base = self.base.predict_proba(np.concatenate([text, image], axis=1))
        t, v = self.head("text", text), self.head("image", image)
        product = np.stack([t[:, 1] * v[:, 1], t[:, 1] * v[:, 0], t[:, 0] * v[:, 1], t[:, 0] * v[:, 0]], axis=1)
        similarity = (text * image).sum(axis=1) / 512
        return base, m.describe(base, product, similarity), similarity

    def __call__(self, text, image):
        base, columns, similarity = self.features(text, image)
        scores = {n: self.gates[n].predict_proba(m.matrix(columns, g))[:, 1] for n, g in METHODS.items()}
        return base, scores, similarity


def donors(frame, same_event, seed=13):
    """Her paylaşıma farklı dosya ve pHash taşıyan başka bir paylaşımın görselini atar."""
    generator = np.random.default_rng(seed)
    event, sha, phash = (frame[c].to_numpy() for c in ("event", "sha256", "phash"))
    chosen = []
    for i in range(len(frame)):
        pool = np.flatnonzero(((event == event[i]) == same_event) & (sha != sha[i]) & (phash != phash[i]))
        chosen.append(generator.choice(pool))
    return np.array(chosen)


def stress(system, data, x, y, corrupt, thresholds):
    """Bozuk, çelişen ve eksik girdi ölçümleri; geliştirme ve test için ortaktır. Eşikler dışarıdan verilir."""
    position = {k: i for i, k in enumerate(data["image_id"])}
    rows = np.array([position[k] for k in corrupt["image_id"]])
    frame = data.iloc[rows].reset_index(drop=True)
    text, image, target = x["text"][rows], x["image"][rows], y[rows]
    text_true = (frame["text_info"] == "informative").to_numpy().astype(int)
    image_true = (frame["image_info"] == "informative").to_numpy().astype(int)

    conditions = {"clean": (text, image, target)}
    for name in corrupt.files:
        if name.startswith(("blur", "lowres", "jpeg", "resized")):
            conditions[name] = (text, unit(corrupt[name]), target)
        elif name.startswith("truncate"):
            conditions[name] = (unit(corrupt[name]), image, target)
    for name, same in (("swap_same_event", True), ("swap_other_event", False)):
        d = donors(frame, same)
        conditions[name] = (text, image[d], (1 - text_true) * 2 + (1 - image_true[d]))

    draws = m.cluster_draws(frame["sha256"], 2000)
    results, kept_clean, report, changes = {}, {}, {}, {}
    for name, (t, v, truth) in conditions.items():
        p, s, sim = system(t, v)
        wrong = (p.argmax(1) != truth).astype(float)
        results[name] = (wrong, s, sim)
        entry = {"error": round(float(wrong.mean()), 4), "clip_similarity": round(float(sim.mean()), 4)}
        for n in METHODS:
            deferred = (s[n] >= thresholds[n]).astype(float)
            if name == "clean":
                kept_clean[n] = deferred
            change = deferred - kept_clean[n]
            changes[n, name] = change
            entry[n] = {
                "deferral_rate_fixed_threshold": round(float(deferred.mean()), 4),
                "deferral_change": round(float(change.mean()), 4),
                "deferral_change_ci95": m.interval([change[d].mean() for d in draws]),
                "automatic_error_fixed_threshold": round(float(wrong[deferred == 0].mean()), 4),
                "automatic_error_20_budget": round(float(m.risk(s[n], wrong, 0.2)), 4),
            }
        difference = [m.risk(s["D5"][d], wrong[d], 0.2) - m.risk(s["D4"][d], wrong[d], 0.2) for d in draws]
        entry["D5_minus_D4_20_budget"] = {
            "difference": round(entry["D5"]["automatic_error_20_budget"] - entry["D4"]["automatic_error_20_budget"], 4),
            "ci95": m.interval(difference)}
        report[name] = entry

    clean = results["clean"]
    detection = {name: {"clip_similarity": round(float(roc_auc_score([0] * len(rows) + [1] * len(rows),
                                                                    np.r_[-clean[2], -results[name][2]])), 4),
                        **{n: round(float(roc_auc_score([0] * len(rows) + [1] * len(rows),
                                                        np.r_[clean[1][n], results[name][1][n]])), 4) for n in METHODS}}
                 for name in ("swap_same_event", "swap_other_event")}

    zeros = np.zeros_like(text)
    missing = {}
    for name, key, vectors, truth, naive in (("image_missing", "text", text, text_true, (text, zeros)),
                                             ("text_missing", "image", image, image_true, (zeros, image))):
        p = system.head(key, vectors)
        wrong = p.argmax(1) != truth
        deferred = 1 - p.max(1) >= thresholds["D5"]
        q, s, _ = system(*naive)
        informative = q[:, 0] + q[:, 1 if key == "text" else 2]
        naive_wrong = (informative >= 0.5) != truth
        naive_deferred = s["D5"] >= thresholds["D5"]
        missing[name] = {
            "fallback": {"error": round(float(wrong.mean()), 4), "deferral_rate": round(float(deferred.mean()), 4),
                         "automatic_error": round(float(wrong[~deferred].mean()), 4)},
            "zero_vector": {"error": round(float(naive_wrong.mean()), 4), "deferral_rate": round(float(naive_deferred.mean()), 4),
                            "automatic_error": round(float(naive_wrong[~naive_deferred].mean()), 4) if (~naive_deferred).any() else None},
        }

    parts = {"posts": len(rows), "conditions": report, "swap_detection_auroc": detection, "missing": missing}
    return parts, changes, draws


def main() -> None:
    system = System()
    dev, x = e.load("dev")
    y = dev["state"].map(e.STATES.index).to_numpy()
    base, scores, similarity = system(x["text"], x["image"])
    reference = np.load(e.DATA / "processed" / "e3_dev_scores.npz")
    assert np.allclose(base, reference["base"], atol=1e-3), "Temel model E3 ile aynı değil"
    for name in METHODS:
        assert np.allclose(scores[name], reference[name][0], atol=1e-3), f"{name} E3 ile aynı değil"
    thresholds = {n: float(np.sort(s)[len(s) - round(0.2 * len(s))]) for n, s in scores.items()}

    corrupt = np.load(e.DATA / "features" / "corrupt_dev.npz")
    parts, _, _ = stress(system, dev, x, y, corrupt, thresholds)
    output = {"split": "dev", "posts": parts.pop("posts"), "thresholds": {k: round(v, 4) for k, v in thresholds.items()}, **parts}
    text_out = json.dumps(output, indent=2, ensure_ascii=False)
    (ROOT / "results" / "e4_dev.json").write_text(text_out + "\n", encoding="utf-8")
    print(text_out)


if __name__ == "__main__":
    main()
