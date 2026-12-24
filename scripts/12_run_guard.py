"""E4b: girdi güvenlik denetimi (keşifsel). Kural ve kabul koşulu plandaki E4b bölümünde önceden yazılıdır.

Eşikler yalnızca temiz eğitim kümesinden gelir. Test kümesi okunmaz.
Kullanım: python scripts/12_run_guard.py
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e4", ROOT / "scripts" / "09_run_e4.py")
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
m, e = r.m, r.e
BUDGET, PRIMARY, RATES, CORRUPT_SHARE = 0.2, 0.05, (0.01, 0.025, 0.05), 0.1
STREAM = ("blur_3", "lowres_3", "swap_same_event", "swap_other_event")
VARIANTS = {"D5": (), "sharp": ("sharp",), "sim": ("sim",), "guard": ("sharp", "sim")}


def limits(signals, rate):
    return {k: float(np.quantile(v, rate)) for k, v in signals.items()}


def flags(signals, limit, parts):
    out = np.zeros(len(signals["sim"]), dtype=bool)
    for k in parts:
        out |= signals[k] < limit[k]
    return out


def order_score(d5, flagged):
    """Denetime takılanlar her zaman önce devredilir; D5 olasılığı 0-1 arasındadır."""
    return d5 + 2.0 * flagged


def threshold(score):
    return float(np.sort(score)[len(score) - round(BUDGET * len(score))])


def load_conditions():
    """Eğitim sinyalleri, geliştirme kayıtları ve her koşul için (hata, D5 puanı, sinyaller)."""
    system = r.System()
    sharp = np.load(e.DATA / "features" / "sharpness.npz")
    where = {k: i for i, k in enumerate(sharp["image_id"])}

    def clean_signals(frame, x):
        rows = [where[k] for k in frame["image_id"]]
        return {"sharp": sharp["clean"][rows, 0], "raw": sharp["clean"][rows, 1],
                "sim": (x["text"] * x["image"]).sum(axis=1) / 512}

    train, tx = e.load("train")
    dev, x = e.load("dev")
    y = dev["state"].map(e.STATES.index).to_numpy()
    base, scores, _ = system(x["text"], x["image"])
    reference = np.load(e.DATA / "processed" / "e3_dev_scores.npz")
    assert np.allclose(base, reference["base"], atol=1e-3) and np.allclose(scores["D5"], reference["D5"][0], atol=1e-3)
    signals = clean_signals(dev, x)
    full = ((base.argmax(1) != y).astype(float), scores["D5"], signals)

    corrupt = np.load(e.DATA / "features" / "corrupt_dev.npz")
    assert (corrupt["image_id"] == sharp["corrupt_id"]).all()
    position = {k: i for i, k in enumerate(dev["image_id"])}
    rows = np.array([position[k] for k in corrupt["image_id"]])
    frame = dev.iloc[rows].reset_index(drop=True)
    text, image, target = x["text"][rows], x["image"][rows], y[rows]
    own = signals["sharp"][rows], signals["raw"][rows]
    raw = {"clean": (text, image, target, own)}
    for name in corrupt.files:
        if name.startswith("truncate"):
            raw[name] = (r.unit(corrupt[name]), image, target, own)
        elif name != "image_id":
            raw[name] = (text, r.unit(corrupt[name]), target, (sharp[name][:, 0], sharp[name][:, 1]))
    text_true, image_true = ((frame[f"{k}_info"] == "informative").to_numpy().astype(int) for k in ("text", "image"))
    for name, same in (("swap_same_event", True), ("swap_other_event", False)):
        d = r.donors(frame, same)
        raw[name] = (text, image[d], (1 - text_true) * 2 + (1 - image_true[d]), (own[0][d], own[1][d]))
    conditions = {}
    for name, (t, v, truth, (s, s_raw)) in raw.items():
        p, score, sim = system(t, v)
        conditions[name] = ((p.argmax(1) != truth).astype(float), score["D5"], {"sharp": s, "raw": s_raw, "sim": sim})
    return train, clean_signals(train, tx), dev, full, frame, conditions


def compare(a, b, wrong, draws):
    values = [m.risk(a[d], wrong[d], BUDGET) - m.risk(b[d], wrong[d], BUDGET) for d in draws]
    return {"difference": round(float(m.risk(a, wrong, BUDGET) - m.risk(b, wrong, BUDGET)), 4), "ci95": m.interval(values)}


def main() -> None:
    train, train_signals, dev, full, frame, conditions = load_conditions()
    n = len(frame)
    draws = m.cluster_draws(frame["sha256"], 2000)
    clean = conditions["clean"]

    detection = {name: {k: round(float(roc_auc_score([0] * n + [1] * n, np.r_[-clean[2][k], -c[2][k]])), 4)
                        for k in ("sharp", "raw", "sim")} for name, c in conditions.items() if name != "clean"}

    report = {}
    for rate in RATES:
        limit = limits(train_signals, rate)
        scored = {name: {v: order_score(c[1], flags(c[2], limit, parts)) for v, parts in VARIANTS.items()}
                  for name, c in conditions.items()}
        full_score = {v: order_score(full[1], flags(full[2], limit, parts)) for v, parts in VARIANTS.items()}
        cut = {v: threshold(s) for v, s in full_score.items()}  # E4'teki gibi tüm temiz geliştirme kümesi
        flagged = flags(full[2], limit, VARIANTS["guard"])
        entry = {
            "limits": {k: round(v, 5) for k, v in limit.items()},
            "train_flagged": round(float(flags(train_signals, limit, VARIANTS["guard"]).mean()), 4),
            "clean_dev": {
                "posts": len(dev), "flagged": round(float(flagged.mean()), 4),
                "error_of_flagged": round(float(full[0][flagged].mean()), 4),
                "error_20_budget": {v: round(float(m.risk(s, full[0], BUDGET)), 4) for v, s in full_score.items()},
                "guard_minus_D5": compare(full_score["guard"], full_score["D5"], full[0], m.cluster_draws(dev["sha256"], 2000)),
            },
            "conditions": {name: {v: {
                "flagged": round(float((scored[name][v] >= 2).mean()), 4),
                "deferral_rate_fixed_threshold": round(float((scored[name][v] >= cut[v]).mean()), 4),
                "automatic_error_fixed_threshold": round(float(c[0][scored[name][v] < cut[v]].mean()), 4)
                if (scored[name][v] < cut[v]).any() else None} for v in VARIANTS} for name, c in conditions.items()},
        }

        # Karışık akış: her tekrarda %10 rastgele paylaşım, rastgele bir ağır bozulmayla değiştirilir.
        wrong = np.stack([clean[0], *[conditions[s][0] for s in STREAM]])
        score = {v: np.stack([scored["clean"][v], *[scored[s][v] for s in STREAM]]) for v in VARIANTS}
        generator = np.random.default_rng(13)

        def stream(rows):
            kind = np.zeros(len(rows), dtype=int)
            kind[generator.choice(len(rows), round(CORRUPT_SHARE * len(rows)), replace=False)] = generator.integers(
                1, len(STREAM) + 1, round(CORRUPT_SHARE * len(rows)))
            result = []
            for v in VARIANTS:
                keep = m.kept(score[v][kind, rows], BUDGET)
                result.append((wrong[kind, rows][keep].mean(), (kind[keep] > 0).sum() / (kind > 0).sum()))
            return result

        points = np.array([stream(np.arange(n)) for _ in range(1000)]).mean(axis=0)
        boots = np.array([stream(d) for d in draws])
        entry["stream"] = {v: {"automatic_error": round(float(points[i, 0]), 4),
                               "corrupted_decided_automatically": round(float(points[i, 1]), 4),
                               "error_minus_D5": round(float(points[i, 0] - points[0, 0]), 4),
                               "error_minus_D5_ci95": m.interval(boots[:, i, 0] - boots[:, 0, 0])}
                           for i, v in enumerate(VARIANTS)}
        report[str(rate)] = entry

    # Eşik yeni afete taşınıyor mu? Eşik diğer altı afetin eğitim kayıtlarından alınır.
    by_event = {}
    for event in sorted(dev["event"].unique()):
        source, held = (train["event"] != event).to_numpy(), (dev["event"] == event).to_numpy()
        limit = limits({k: v[source] for k, v in train_signals.items()}, PRIMARY)
        held_signals = {k: v[held] for k, v in full[2].items()}
        by_event[event] = {"posts": int(held.sum()), **{v: round(float(flags(held_signals, limit, p).mean()), 4)
                                                       for v, p in VARIANTS.items() if p}}

    main_entry = report[str(PRIMARY)]
    price, gain = main_entry["clean_dev"]["guard_minus_D5"]["difference"], main_entry["stream"]["guard"]["error_minus_D5_ci95"]
    output = {"split": "dev", "exploratory": True, "primary_rate": PRIMARY, "stream_corrupted_share": CORRUPT_SHARE,
              "detection_auroc": detection, "rates": report, "flagged_by_unseen_event": by_event,
              "decision": {"clean_price_ok": bool(price <= 0.01), "stream_gain_ok": bool(gain[1] < 0),
                           "accepted": bool(price <= 0.01 and gain[1] < 0)}}
    (ROOT / "results" / "guard_dev.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AUROC", *[f"{k} {v}" for k, v in detection.items()], sep="\n")
    for rate, entry in report.items():
        print("\n==", rate, entry["limits"], entry["train_flagged"], entry["clean_dev"], *[f"{k} {v}" for k, v in entry["stream"].items()], sep="\n")
    for name, c in main_entry["conditions"].items():
        print(name, *[f"{v} {tuple(x.values())}" for v, x in c.items()])
    print(by_event, output["decision"], sep="\n")


if __name__ == "__main__":
    main()
