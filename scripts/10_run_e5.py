"""E5: görülmemiş afet. Her turda bir afet eğitim, ayar seçimi, sıcaklık ve eşikten tamamen çıkarılır.

Model diğer altı afetin eğitim bölümüyle kurulur; dışarıda kalan afetin eğitim + geliştirme kayıtlarında ölçülür.
Test bölümü okunmaz.

Kullanım: python scripts/10_run_e5.py
"""

import importlib.util
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e3", ROOT / "scripts" / "07_run_e3.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)
e = m.e
C_GRID = [0.03, 0.1, 0.3, 1.0]
EVENTS = ["california_wildfires", "hurricane_harvey", "hurricane_irma", "hurricane_maria",
          "iraq_iran_earthquake", "mexico_earthquake", "srilanka_floods"]
METHODS = {"D4": ["C"], "D5": ["C", *m.RELATIONS], "D6_only_R_states": ["C", "R_states"]}


def fit(x, y, c, tau=0.0):
    share = np.bincount(y) / len(y)
    weight = share ** -tau
    weight /= (weight * share).sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(C=c / 100, max_iter=300, class_weight=dict(enumerate(weight))).fit(x, y)


def out_of_fold(x, y, folds, c, tau=0.0):
    p = np.full((len(y), y.max() + 1), np.nan)
    for train, held in folds:
        p[held] = fit(x[train], y[train], c, tau).predict_proba(x[held])
    return p


def select_c(x, y, folds):
    tried = {c: out_of_fold(x, y, folds, c) for c in C_GRID}
    best = min(tried, key=lambda c: log_loss(y, tried[c], labels=range(y.max() + 1)))
    return best, tried[best]


def product(t, v):
    return np.stack([t[:, 1] * v[:, 1], t[:, 1] * v[:, 0], t[:, 0] * v[:, 1], t[:, 0] * v[:, 0]], axis=1)


def run(event):
    start = time.time()
    (train, a), (dev, b) = e.load("train"), e.load("dev")
    frame = pd.concat([train, dev], ignore_index=True)
    x = {k: np.concatenate([a[k], b[k]]) for k in ("text", "image", "joint")}
    y = frame["state"].map(e.STATES.index).to_numpy()
    groups = e.groups_of(frame)
    held_event = (frame["event"] == event).to_numpy()
    # Dışarıdaki afetle aynı tweet, metin veya görseli paylaşan kayıtlar da eğitimden çıkar.
    linked = np.isin(groups, groups[held_event])
    source = np.flatnonzero((frame["split"] == "train").to_numpy() & ~linked)
    target = np.flatnonzero(held_event)
    assert event not in set(frame["event"].iloc[source])

    ys, folds = y[source], m.folds_of(y[source], groups[source])
    xs, xt = ({k: v[i] for k, v in x.items()} for i in (source, target))

    c, plain = select_c(xs["joint"], ys, folds)
    draws = m.cluster_draws(groups[source], 500)
    plain_f1, _ = e.bootstrap_scores(ys, [plain.argmax(1)], draws)
    plain_accuracy = (plain.argmax(1) == ys).mean()
    tau, oof = 0.0, plain
    for candidate in m.TAUS:  # 07'deki kabul kuralının aynısı
        p = out_of_fold(xs["joint"], ys, folds, c, candidate)
        f1, _ = e.bootstrap_scores(ys, [p.argmax(1)], draws)
        accepted = (p.argmax(1) == ys).mean() >= plain_accuracy - m.MAX_ACCURACY_LOSS and m.interval(f1 - plain_f1)[0] > 0
        if accepted and e.macro_f1(ys, p) > e.macro_f1(ys, oof):
            tau, oof = candidate, p
    base = fit(xs["joint"], ys, c, tau).predict_proba(xt["joint"])

    heads, heads_oof = {}, {}
    for k in ("text", "image"):
        label = (frame[f"{k}_info"] == "informative").to_numpy().astype(int)[source]
        head_c, heads_oof[k] = select_c(xs[k], label, folds)
        heads[k] = fit(xs[k], label, head_c).predict_proba(xt[k])

    def columns(p, h, z):
        return m.describe(p, product(h["text"], h["image"]), (z["text"] * z["image"]).sum(axis=1) / 512)

    source_columns, target_columns = columns(oof, heads_oof, xs), columns(base, heads, xt)
    wrong = (oof.argmax(1) != ys).astype(int)
    wrong_target = (base.argmax(1) != y[target]).astype(int)

    t, scaled = m.temperature(oof, ys)
    source_scores = {"D1": -scaled(t).max(axis=1)}
    scores = {"D1": -m.temperature(base, y[target])[1](t).max(axis=1)}  # t yalnızca kaynak afetlerden
    for name, parts in METHODS.items():
        z, best = m.matrix(source_columns, parts), None
        for setting in m.GATE_GRID:
            out = np.zeros(len(ys))
            for tr, held in folds:
                out[held] = m.make_gate(setting, e.SEEDS[0]).fit(z[tr], wrong[tr]).predict_proba(z[held])[:, 1]
            loss = log_loss(wrong, out)
            if best is None or loss < best[0]:
                best = (loss, setting, out)
        source_scores[name] = best[2]
        scores[name] = m.make_gate(best[1], e.SEEDS[0]).fit(z, wrong).predict_proba(m.matrix(target_columns, parts))[:, 1]

    entry = {"source_posts": len(source), "posts": len(target), "C": c, "tau": tau,
             "accuracy": round(float(1 - wrong_target.mean()), 4), "macro_f1": round(float(e.macro_f1(y[target], base)), 4),
             "methods": {}}
    for name, s in scores.items():
        threshold = np.sort(source_scores[name])[len(ys) - round(0.2 * len(ys))]
        automatic = s < threshold
        entry["methods"][name] = {
            "error_20_budget": round(float(m.risk(s, wrong_target, 0.2)), 4),
            "deferral_rate_fixed_threshold": round(float(1 - automatic.mean()), 4),
            "automatic_error_fixed_threshold": round(float(wrong_target[automatic].mean()), 4),
        }

    # Afeti eğitimde görmüş ana modelle yalnızca ortak geliştirme kayıtlarında karşılaştırma
    saved = np.load(e.DATA / "processed" / "e3_dev_scores.npz")
    seen = dict(zip(saved["dev_id"], saved["wrong"]))
    is_dev = (frame["split"].iloc[target] == "dev").to_numpy()
    ids = frame["image_id"].iloc[target].to_numpy(dtype=str)[is_dev]
    entry["dev_posts"] = int(is_dev.sum())
    entry["dev_accuracy_unseen"] = round(float(1 - wrong_target[is_dev].mean()), 4)
    entry["dev_accuracy_seen"] = round(float(1 - np.mean([seen[i] for i in ids])), 4)
    entry["seconds"] = round(time.time() - start)

    boot = m.cluster_draws(groups[target], 1000)
    samples = {n: np.array([m.risk(s[d], wrong_target[d], 0.2) for d in boot]) for n, s in scores.items()}
    return event, entry, samples


def main() -> None:
    events, samples = {}, {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for event, entry, sample in pool.map(run, EVENTS):
            events[event], samples[event] = entry, sample
            print(event, json.dumps(entry), flush=True)

    names = ["D1", *METHODS]
    macro = {n: {k: round(float(np.mean([events[v]["methods"][n][k] for v in EVENTS])), 4)
                 for k in ("error_20_budget", "deferral_rate_fixed_threshold", "automatic_error_fixed_threshold")} for n in names}
    comparisons = {}
    for other in ("D4", "D1", "D6_only_R_states"):
        difference = np.mean([samples[v]["D5"] - samples[v][other] for v in EVENTS], axis=0)
        comparisons[f"D5 - {other}"] = {
            "macro_difference": round(macro["D5"]["error_20_budget"] - macro[other]["error_20_budget"], 4),
            "ci95": m.interval(difference),
            "by_event": {v: round(events[v]["methods"]["D5"]["error_20_budget"] - events[v]["methods"][other]["error_20_budget"], 4)
                         for v in EVENTS}}
    report = {
        "splits_used": ["train", "dev"], "events": events,
        "macro": {"accuracy": round(float(np.mean([events[v]["accuracy"] for v in EVENTS])), 4),
                  "macro_f1": round(float(np.mean([events[v]["macro_f1"] for v in EVENTS])), 4), "methods": macro},
        "worst_event_by_accuracy": min(EVENTS, key=lambda v: events[v]["accuracy"]),
        "comparisons_20_budget": comparisons,
    }
    (ROOT / "results" / "e5_dev.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["macro"]), json.dumps(comparisons))


if __name__ == "__main__":
    main()
