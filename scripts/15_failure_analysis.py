"""E9: test kümesindeki yüksek güvenli yanlış kararların analizi (test sonrası, keşifsel).

--prepare: 50 hata ve 25 doğru kararı karıştırıp etiketsiz inceleme sayfaları üretir (repo dışına).
Varsayılan: results/failure_review.csv dosyasındaki kör yargıları gerçek etiket ve tahminle karşılaştırır.

Kullanım: python scripts/15_failure_analysis.py [--prepare]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e3", ROOT / "scripts" / "07_run_e3.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)
e = m.e
REVIEW = ROOT / "results" / "failure_review.csv"
SHEETS = e.DATA / "review"
ERRORS, CONTROLS, PER_SHEET = 50, 25, 6


def load():
    frame, _ = e.load("test", allow_test=True)
    saved = np.load(e.DATA / "processed" / "test_scores.npz")
    assert (frame["image_id"].to_numpy(dtype=str) == saved["image_id"]).all()
    frame["predicted"] = [e.STATES[i] for i in saved["base"].argmax(1)]
    frame["confidence"], frame["risk"] = saved["base"].max(1), saved["D5"][0]
    frame["wrong"] = frame["predicted"] != frame["state"]
    frame["automatic"] = False
    frame.loc[m.kept(frame["risk"].to_numpy(), 0.2), "automatic"] = True
    return frame


def select(frame):
    automatic = frame[frame["automatic"]]
    errors = automatic[automatic["wrong"]].sort_values("risk", kind="stable").head(ERRORS)
    similar = automatic[~automatic["wrong"] & (automatic["risk"] <= errors["risk"].max())]
    chosen = pd.concat([errors, similar.sample(CONTROLS, random_state=13)])
    return chosen.sample(frac=1, random_state=13).reset_index(drop=True)


def prepare(chosen):
    import matplotlib
    matplotlib.use("Agg")
    import textwrap

    import matplotlib.pyplot as plt
    from PIL import Image

    SHEETS.mkdir(exist_ok=True)
    for start in range(0, len(chosen), PER_SHEET):
        figure, axes = plt.subplots(2, 3, figsize=(15, 11))
        for axis in axes.flat:
            axis.axis("off")
        for number, (axis, row) in enumerate(zip(axes.flat, chosen.iloc[start:start + PER_SHEET].itertuples()), start + 1):
            with Image.open(e.DATA / "raw" / row.image_path) as image:
                image = image.convert("RGB")
                image.thumbnail((700, 560))
                axis.imshow(image)
            text = "\n".join(textwrap.wrap(row.tweet_text.replace("$", r"\$"), 62))
            axis.set_title(f"#{number}  [{row.event}]\n{text}", fontsize=9, loc="left")
        figure.tight_layout()
        figure.savefig(SHEETS / f"sheet_{start // PER_SHEET + 1:02d}.png", dpi=95)
        plt.close(figure)


def share(mask):
    return {"count": int(mask.sum()), "share": round(float(mask.mean()), 4)}


def analyse(frame, chosen):
    auto = frame[frame["automatic"]]
    wrong = auto[auto["wrong"]]
    words = auto["tweet_text"].str.replace(r"http\S+", "", regex=True).str.split().str.len()
    clear = auto[["text_info_conf", "image_info_conf"]].astype(float).min(axis=1)
    quartile = pd.qcut(words, 4)
    report = {
        "split": "test", "exploratory_after_test": True,
        "automatic": len(auto), "automatic_errors": len(wrong),
        "errors_by_type": {f"{a} -> {b}": int(n) for (a, b), n in wrong.groupby(["state", "predicted"]).size().sort_values(ascending=False).items()},
        "missed_informative": {"count": int(((auto["predicted"] == "neither") & (auto["state"] != "neither")).sum()),
                               "of_predicted_neither": int((auto["predicted"] == "neither").sum())},
        "wrong_text_part": share(wrong["predicted"].isin(["both", "text_only"]) != wrong["state"].isin(["both", "text_only"])),
        "wrong_image_part": share(wrong["predicted"].isin(["both", "image_only"]) != wrong["state"].isin(["both", "image_only"])),
        "error_by_event": {k: {"posts": len(g), "error": round(float(g["wrong"].mean()), 4)} for k, g in auto.groupby("event")},
        "error_by_true_state": {k: {"posts": len(g), "error": round(float(g["wrong"].mean()), 4)} for k, g in auto.groupby("state")},
        "error_by_text_words": {str(k): round(float(v), 4) for k, v in auto["wrong"].groupby(quartile, observed=True).mean().items()},
        "error_by_annotator_confidence": {name: {"posts": int(g.sum()), "error": round(float(auto["wrong"][g].mean()), 4)}
                                          for name, g in (("both labels 1.0", clear >= 0.999), ("lower", clear < 0.999))},
        "reviewed_confidence_range": [round(float(chosen.loc[chosen["wrong"], "confidence"].min()), 3),
                                      round(float(chosen.loc[chosen["wrong"], "confidence"].max()), 3)],
    }
    if REVIEW.exists():
        review = pd.read_csv(REVIEW, dtype=str, keep_default_na=False)
        assert (review["image_id"] == chosen["image_id"]).all()
        names = {("1", "1"): "both", ("1", "0"): "text_only", ("0", "1"): "image_only", ("0", "0"): "neither"}
        chosen = chosen.assign(judged=[names[k] for k in zip(review["text"], review["image"])], flags=review["flags"])
        flags = sorted({f for row in review["flags"] for f in row.split() if f})

        def summary(group):
            return {"posts": len(group), "matches_label": int((group["judged"] == group["state"]).sum()),
                    "matches_model": int((group["judged"] == group["predicted"]).sum()),
                    "flags": {f: int(group["flags"].str.split().apply(lambda v: f in v).sum()) for f in flags}}

        errors = chosen[chosen["wrong"]]
        outcome = np.select([errors["judged"] == errors["predicted"], errors["judged"] == errors["state"]],
                            ["label_disputed", "model_error"], "unclear")
        report["blind_review"] = {
            "reviewer": "one AI assistant (Claude); not a human annotation",
            "errors": summary(errors), "correct_controls": summary(chosen[~chosen["wrong"]]),
            "outcome": {k: int(v) for k, v in pd.Series(outcome).value_counts().items()},
            "outcome_by_type": {f"{a} -> {b}": {k: int(v) for k, v in g.value_counts().items()} for (a, b), g in
                                pd.Series(outcome, index=errors.index).groupby([errors["state"], errors["predicted"]])}}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    prepare_only = parser.parse_args().prepare
    frame = load()
    chosen = select(frame)
    if prepare_only:
        prepare(chosen)
        print("hazır:", SHEETS)
        return
    text = json.dumps(analyse(frame, chosen), indent=2, ensure_ascii=False)
    (ROOT / "results" / "failure_analysis.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
