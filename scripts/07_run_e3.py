"""Temel modeli sabitler ve E3'ü (devretme ablation'ı) geliştirme kümesinde çalıştırır.

1. Sınıf ağırlığı yalnızca eğitim içi kat dışı (OOF) tahminlerle bir kez denenir. Ağırlık (1/sıklık)^tau.
   Kabul kuralı: OOF doğruluk kaybı en çok 1 puan VE macro-F1 farkının %95 aralığı sıfırın üstünde.
2. Devretme modülü, temel modelin OOF hatalarını tahmin etmeyi öğrenir; ayarları da eğitim içinde seçilir.
Geliştirme kümesi hiçbir seçimde kullanılmaz. Test kümesi okunmaz.

Kullanım: python scripts/07_run_e3.py
"""

import importlib.util
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e1_e2", ROOT / "scripts" / "06_train_e1_e2.py")
e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e)

BASE_C = 0.1  # E1'de çapraz doğrulamayla seçilen lojistik regresyon ayarı
TAUS = [0.25, 0.5, 0.75, 1.0]
MAX_ACCURACY_LOSS = 0.01
BUDGETS = [0.1, 0.2, 0.3]
GATE_GRID = [("lr", c) for c in (0.01, 0.1, 1.0)] + [("gbm", leaves) for leaves in (4, 8, 16)]
GROUPS = {
    "C": ["max_prob", "entropy", "margin", "text_conf", "image_conf"],
    "R_js": ["js_heads"],
    "R_clip": ["clip_similarity"],
    "R_states": [f"p_{s}" for s in e.STATES],
    "R_product": ["js_base_product", "product_prob_of_prediction"],
}
RELATIONS = [g for g in GROUPS if g != "C"]
GATES = {
    "D4": ["C"],
    "D5": ["C", *RELATIONS],
    **{f"D6_no_{g}": ["C", *[r for r in RELATIONS if r != g]] for g in RELATIONS},
    "D6_only_R_states": ["C", "R_states"],
}


def fit_weighted(x, y, evaluate, tau):
    share = np.bincount(y, minlength=4) / len(y)
    weight = share ** -tau
    weight /= (weight * share).sum()  # ortalama örnek ağırlığı 1 kalır, düzenlileştirme değişmez
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=BASE_C / 100, max_iter=300, class_weight=dict(enumerate(weight))).fit(x, y)
    return model.predict_proba(evaluate)


DATA = {}


def start_worker():
    train, features = e.load("train")
    DATA["x"], DATA["y"] = features["joint"], train["state"].map(e.STATES.index).to_numpy()
    DATA["folds"] = folds_of(DATA["y"], e.groups_of(train))


def folds_of(y, groups):
    return list(StratifiedGroupKFold(e.FOLDS, shuffle=True, random_state=13).split(y, y, groups))


def weight_job(job):
    tau, fold = job
    fit, held = DATA["folds"][fold]
    return job, held, fit_weighted(DATA["x"][fit], DATA["y"][fit], DATA["x"][held], tau)


def cluster_draws(keys, count, seed=13):
    _, inverse = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    generator = np.random.default_rng(seed)
    return [np.concatenate([members[c] for c in generator.integers(len(members), size=len(members))])
            for _ in range(count)]


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1)


def js(p, q):
    return entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2


def temperature(p, y):
    logits = np.log(np.clip(p, 1e-12, 1))

    def scaled(t):
        z = logits / t
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    return minimize_scalar(lambda t: log_loss(y, scaled(t), labels=range(4)), bounds=(0.2, 5), method="bounded").x, scaled


def describe(base, product, similarity) -> dict:
    """Devretme özellikleri. Bağımsız çarpım, tek modaliteli başlıkların olasılıklarını aynen taşır."""
    ordered = np.sort(base, axis=1)
    text = product[:, 0] + product[:, 1]
    image = product[:, 0] + product[:, 2]
    columns = {
        "max_prob": ordered[:, -1],
        "entropy": entropy(base),
        "margin": ordered[:, -1] - ordered[:, -2],
        "text_conf": np.maximum(text, 1 - text),
        "image_conf": np.maximum(image, 1 - image),
        "js_heads": js(np.stack([text, 1 - text], 1), np.stack([image, 1 - image], 1)),
        "clip_similarity": similarity,
        "js_base_product": js(base, product),
        "product_prob_of_prediction": product[np.arange(len(base)), base.argmax(axis=1)],
    }
    columns.update({f"p_{s}": base[:, i] for i, s in enumerate(e.STATES)})
    return columns


def matrix(columns, groups):
    return np.stack([columns[c] for g in groups for c in GROUPS[g]], axis=1).astype(np.float64)


def make_gate(setting, seed):
    family, value = setting
    if family == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=2000))
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=120, max_leaf_nodes=value, min_samples_leaf=40,
                                          l2_regularization=1.0, max_features=0.5, early_stopping=False, random_state=seed)


def train_gate(x, wrong, folds, evaluate):
    """Ayarı eğitim içi log-loss ile seçer, tüm eğitimde yeniden kurar."""
    best = None
    for setting in GATE_GRID:
        out = np.zeros(len(wrong))
        for fit, held in folds:
            out[held] = make_gate(setting, e.SEEDS[0]).fit(x[fit], wrong[fit]).predict_proba(x[held])[:, 1]
        loss = log_loss(wrong, out)
        if best is None or loss < best["cv_log_loss"]:
            best = {"setting": setting, "cv_log_loss": loss, "cv_auroc": roc_auc_score(wrong, out)}
    seeds = e.SEEDS if best["setting"][0] == "gbm" else e.SEEDS[:1]
    return best, [make_gate(best["setting"], s).fit(x, wrong).predict_proba(evaluate)[:, 1] for s in seeds]


def kept(score, budget):
    """En riskli paylaşımlar devredildikten sonra otomatik kalanlar."""
    return np.argsort(score, kind="stable")[:len(score) - round(budget * len(score))]


def risk(score, wrong, budget):
    return wrong[kept(score, budget)].mean()


def aurc(score, wrong):
    return (np.cumsum(wrong[np.argsort(score, kind="stable")]) / np.arange(1, len(wrong) + 1)).mean()


def interval(values):
    return [round(float(q), 4) for q in np.nanpercentile(values, [2.5, 97.5])]


def choose_base(train, y, saved):
    folds = range(e.FOLDS)
    oof = {tau: np.full((len(y), 4), np.nan) for tau in TAUS}
    with ProcessPoolExecutor(max_workers=4, initializer=start_worker) as pool:
        for (tau, _), held, p in pool.map(weight_job, [(t, k) for t in TAUS for k in folds]):
            oof[tau][held] = p
    oof[0.0] = saved["oof_lr_joint"].astype(np.float64)

    draws = cluster_draws(e.groups_of(train), 1000)
    base_f1, base_accuracy = e.bootstrap_scores(y, [oof[0.0].argmax(1)], draws)
    reference = {"accuracy": (oof[0.0].argmax(1) == y).mean(), "macro_f1": e.macro_f1(y, oof[0.0])}
    trials, winner = {}, 0.0
    for tau in TAUS:
        p = oof[tau]
        f1, _ = e.bootstrap_scores(y, [p.argmax(1)], draws)
        accuracy, score = (p.argmax(1) == y).mean(), e.macro_f1(y, p)
        ci = interval(f1 - base_f1)
        accepted = bool(accuracy >= reference["accuracy"] - MAX_ACCURACY_LOSS and ci[0] > 0)
        trials[str(tau)] = {"oof_accuracy": round(float(accuracy), 4), "oof_macro_f1": round(float(score), 4),
                            "macro_f1_gain_ci95": ci, "accepted": accepted}
        if accepted and score > (e.macro_f1(y, oof[winner]) if winner else reference["macro_f1"]):
            winner = tau
    report = {"rule": "OOF doğruluk kaybı <= 0.01 ve macro-F1 farkının %95 alt sınırı > 0; uygunlar içinde en yüksek macro-F1",
              "unweighted": {f"oof_{k}": round(float(v), 4) for k, v in reference.items()},
              "trials": trials, "chosen_tau": winner}
    return winner, oof[winner], report


def analyse(frame, y, base, scores):
    """Devretme yöntemlerinin ölçütleri ve eşleştirilmiş farkları; geliştirme ve test için ortaktır."""
    wrong = (base.argmax(1) != y).astype(int)
    disagree = (frame["text_info"] != frame["image_info"]).to_numpy()
    missed = ((base.argmax(1) == 3) & (y != 3)).astype(int)
    methods = {"D0": {"selective_error": {str(b): round(float(wrong.mean()), 4) for b in BUDGETS},
                      "aurc": round(float(wrong.mean()), 4)},
               "D7": {"selective_error": {str(b): round(float(risk(wrong, wrong, b)), 4) for b in BUDGETS},
                      "aurc": round(float(aurc(wrong, wrong)), 4)}}
    for name, runs in scores.items():
        keep = [kept(s, 0.2) for s in runs]
        methods[name] = {
            "selective_error": {str(b): round(float(np.mean([risk(s, wrong, b) for s in runs])), 4) for b in BUDGETS},
            "aurc": round(float(np.mean([aurc(s, wrong) for s in runs])), 4),
            "error_auroc": round(float(np.mean([roc_auc_score(wrong, s) for s in runs])), 4),
            "seed_sd_at_20": round(float(np.std([risk(s, wrong, 0.2) for s in runs], ddof=1)), 4) if len(runs) > 1 else None,
            "deferred_share_of_disagreements_at_20": round(float(np.mean([1 - disagree[k].sum() / disagree.sum() for k in keep])), 4),
            "missed_informative_at_20": round(float(np.mean([missed[k].sum() for k in keep])), 1),
        }

    draws = cluster_draws(frame["sha256"], 2000)
    samples = {n: {"risk": {b: np.zeros(len(draws)) for b in BUDGETS}, "aurc": np.zeros(len(draws)),
                   "gap": np.zeros(len(draws))} for n in scores}
    for i, draw in enumerate(draws):
        w, d = wrong[draw], disagree[draw]
        for name, runs in scores.items():
            for s in runs:
                order = np.argsort(s[draw], kind="stable")
                errors = np.cumsum(w[order]) / np.arange(1, len(w) + 1)
                samples[name]["aurc"][i] += errors.mean() / len(runs)
                for b in BUDGETS:
                    samples[name]["risk"][b][i] += errors[len(w) - round(b * len(w)) - 1] / len(runs)
                k = order[:len(w) - round(0.2 * len(w))]
                samples[name]["gap"][i] += (w[k][d[k]].mean() - w[k][~d[k]].mean()) / len(runs)

    def gap(name):
        return np.mean([wrong[k][disagree[k]].mean() - wrong[k][~disagree[k]].mean()
                        for k in (kept(s, 0.2) for s in scores[name])])

    comparisons = {}
    pairs = [("D5", o) for o in ("D4", "D1", "D2", "D3", *[g for g in GATES if g.startswith("D6")])] + [("D4", "D1")]
    for a, b in pairs:
        entry = {str(q): {"difference": round(float(np.mean([risk(s, wrong, q) for s in scores[a]])
                                                      - np.mean([risk(s, wrong, q) for s in scores[b]])), 4),
                          "ci95": interval(samples[a]["risk"][q] - samples[b]["risk"][q])} for q in BUDGETS}
        entry["aurc"] = {"difference": round(float(np.mean([aurc(s, wrong) for s in scores[a]])
                                                     - np.mean([aurc(s, wrong) for s in scores[b]])), 4),
                         "ci95": interval(samples[a]["aurc"] - samples[b]["aurc"])}
        comparisons[f"{a} - {b}"] = entry

    h3 = {"difference": round(float(gap("D5") - gap("D4")), 4), "ci95": interval(samples["D5"]["gap"] - samples["D4"]["gap"])}
    return methods, comparisons, h3, samples


def main() -> None:
    train, train_x = e.load("train")
    dev, dev_x = e.load("dev")
    y, y_dev = (f["state"].map(e.STATES.index).to_numpy() for f in (train, dev))
    saved = np.load(e.DATA / "processed" / "e1_e2_predictions.npz")
    assert (saved["train_id"] == train["image_id"].to_numpy(dtype=str)).all()
    assert (saved["dev_id"] == dev["image_id"].to_numpy(dtype=str)).all()

    tau, base_oof, base_report = choose_base(train, y, saved)
    base_dev = saved["dev_lr_joint"][0].astype(np.float64) if tau == 0 else fit_weighted(train_x["joint"], y, dev_x["joint"], tau)
    base_report["dev"] = e.aggregate([e.evaluate(y_dev, base_dev)])
    (ROOT / "results" / "base_model.json").write_text(
        json.dumps(base_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def similarity(x):
        return (x["text"] * x["image"]).sum(axis=1) / x["text"].shape[1]

    columns = describe(base_oof, saved["oof_independent_product"].astype(np.float64), similarity(train_x))
    columns_dev = describe(base_dev, saved["dev_independent_product"][0].astype(np.float64), similarity(dev_x))
    wrong = (base_oof.argmax(1) != y).astype(int)
    wrong_dev = (base_dev.argmax(1) != y_dev).astype(int)
    folds = folds_of(y, e.groups_of(train))

    t, _ = temperature(base_oof, y)
    calibrated = temperature(base_dev, y_dev)[1](t)  # sıcaklık yalnızca eğitim OOF'undan gelir
    scores = {"D1": [-calibrated.max(axis=1)], "D2": [entropy(calibrated)], "D3": [columns_dev["js_heads"]]}
    gates = {}
    for name, groups in GATES.items():
        gates[name], scores[name] = train_gate(matrix(columns, groups), wrong, folds, matrix(columns_dev, groups))
        gates[name] = {"setting": gates[name]["setting"], "cv_log_loss": round(gates[name]["cv_log_loss"], 4),
                       "cv_auroc": round(gates[name]["cv_auroc"], 4)}

    methods, comparisons, h3, _ = analyse(dev, y_dev, base_dev, scores)
    disagree = (dev["text_info"] != dev["image_info"]).to_numpy()
    report = {
        "split": "dev", "posts": len(y_dev), "disagreements": int(disagree.sum()), "base_tau": tau,
        "base_error": round(float(wrong_dev.mean()), 4), "oof_error": round(float(wrong.mean()), 4),
        "temperature": round(float(t), 3), "gates": gates, "methods": methods, "comparisons": comparisons,
        "H1": {"budget": 0.2, **comparisons["D5 - D4"]["0.2"], "required_difference": -0.01},
        "H3_disagree_minus_agree": h3,
    }
    np.savez(e.DATA / "processed" / "e3_dev_scores.npz", dev_id=dev["image_id"].to_numpy(dtype=str), base=base_dev,
             wrong=wrong_dev, **{n: np.stack(r) for n, r in scores.items()})
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (ROOT / "results" / "e3_dev.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(base_report, ensure_ascii=False))
    print(text)


if __name__ == "__main__":
    main()
