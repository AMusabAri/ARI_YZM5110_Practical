"""E1 (basit referanslar) ve E2 (modalite katkısı): dört kanıt durumunun sınıflandırılması.

Ayarlar ve epoch sayısı yalnızca eğitim kümesinde, gruplu 5 katlı çapraz doğrulamada en düşük
log-loss ile seçilir: devretme güven skorlarına dayandığı için olasılık kalitesi önemlidir ve
macro-F1 epoch'lar arasında çok oynaktır. Geliştirme kümesi seçimde kullanılmaz, yalnızca raporlanır. Test kümesi okunmaz.

Kullanım: python scripts/06_train_e1_e2.py
"""

import json
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))
STATES = ["both", "text_only", "image_only", "neither"]
SEEDS = [13, 29, 47, 71, 97]
FOLDS, EPOCHS, BOOTSTRAPS = 5, 15, 2000
BUDGETS = [0.1, 0.2, 0.3]
INPUTS = ["text", "image", "joint"]
# Her model ailesi girdi başına 6 ayar dener.
LR_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
MLP_GRID = [(hidden, dropout) for hidden in (128, 512) for dropout in (0.2, 0.5, 0.7)]


def groups_of(frame: pd.DataFrame) -> np.ndarray:
    """Aynı tweet'i, metni veya görseli paylaşan kayıtları tek gruba toplar."""
    parent = list(range(len(frame)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in ("tweet_id", "text_norm", "sha256", "phash_key"):
        first = {}
        for i, value in enumerate(frame[column]):
            if value:
                parent[find(i)] = find(first.setdefault(value, i))
    return np.array([find(i) for i in range(len(frame))])


def load(split: str, allow_test: bool = False) -> tuple[pd.DataFrame, dict]:
    assert split in ("train", "dev") or (split == "test" and allow_test), "Test kümesini yalnızca 13_final_evaluation.py açar"
    processed = DATA / "processed"
    posts = pd.read_csv(processed / "posts.csv", dtype=str, keep_default_na=False)
    hashes = pd.read_csv(processed / "image_hashes.csv", dtype=str, keep_default_na=False)
    excluded = set(pd.read_csv(processed / "image_exclusions.csv", dtype=str)["image_id"])
    posts = posts.merge(hashes[["image_id", "sha256", "phash", "usable"]], on="image_id", validate="one_to_one")
    posts["phash_key"] = np.where(posts["usable"] == "True", posts["phash"], "")
    posts["text_norm"] = [" ".join(re.sub(r"http\S+", "", t.lower()).split()) for t in posts["tweet_text"]]

    frame = posts[posts["split"] == split].reset_index(drop=True)
    stored = np.load(DATA / "features" / f"{split}.npz")
    assert (stored["image_id"] == frame["image_id"].to_numpy(dtype=str)).all()
    keep = (~frame["image_id"].isin(excluded) & (frame["drop_from_train"] != "True")).to_numpy()
    frame = frame[keep].reset_index(drop=True)
    t, v = (stored[k][keep].astype(np.float32) for k in ("text", "image"))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.float32(np.sqrt(t.shape[1]))  # birim vektörleri yaklaşık birim varyansa taşır
    features = {
        "text": t * scale,
        "image": v * scale,
        "joint": np.concatenate([t * scale, v * scale], axis=1),
        "joint_interaction": np.concatenate(
            [t * scale, v * scale, t * v * scale**2, np.abs(t - v) * scale], axis=1),
    }
    return frame, features


def mlp_input(name: str) -> str:
    return "joint_interaction" if name == "joint" else name


def fit_mlp(x, y, evaluate, hidden, dropout, seed, epochs, every_epoch):
    """Epoch başına (ya da yalnız son epoch için) değerlendirme olasılıklarını döndürür."""
    torch.manual_seed(seed)
    x, y, evaluate = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(evaluate)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, len(STATES)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    outputs = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        for batch in order.split(256):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimizer.step()
        if every_epoch or epoch == epochs - 1:
            model.eval()
            with torch.inference_mode():
                outputs.append(model(evaluate).softmax(1).numpy())
    return np.stack(outputs)


def fit_lr(x, y, evaluate, c):
    # Özellikler ölçeklendiği için C, kare ölçek kadar küçültülür.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=c / 100, max_iter=300).fit(x, y)
    return model.predict_proba(evaluate)


STATE = {}


def start_worker():
    torch.set_num_threads(1)
    STATE["train"], STATE["x"] = load("train")
    STATE["y"] = STATE["train"]["state"].map(STATES.index).to_numpy()
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=13)
    STATE["folds"] = list(folds.split(STATE["y"], STATE["y"], groups_of(STATE["train"])))
    STATE["dev_x"] = load("dev")[1]


def target(name: str) -> np.ndarray:
    if name == "state":
        return STATE["y"]
    return (STATE["train"][name] == "informative").to_numpy().astype(int)


def cv_job(job):
    family, inputs, label, setting, fold, epochs = job
    fit, held = STATE["folds"][fold]
    y = target(label)
    if family == "lr":
        x = STATE["x"][inputs]
        return job, held, fit_lr(x[fit], y[fit], x[held], setting)[None]
    x = STATE["x"][mlp_input(inputs)]
    return job, held, fit_mlp(x[fit], y[fit], x[held], *setting, 13, epochs or EPOCHS, epochs is None)


def final_job(job):
    family, inputs, label, setting, seed, epochs = job
    y = target(label)
    if family == "lr":
        return job, fit_lr(STATE["x"][inputs], y, STATE["dev_x"][inputs], setting)
    key = mlp_input(inputs)
    return job, fit_mlp(STATE["x"][key], y, STATE["dev_x"][key], *setting, seed, epochs, False)[0]


def macro_f1(y, p):
    return f1_score(y, p.argmax(1), average="macro", labels=range(p.shape[1]), zero_division=0)


def evaluate(y, p) -> dict:
    prediction, confidence = p.argmax(1), p.max(1)
    wrong = (prediction != y)[np.argsort(-confidence, kind="stable")]
    risk = {f"{int(b * 100)}": round(float(wrong[:len(y) - round(b * len(y))].mean()), 4) for b in BUDGETS}
    return {
        "accuracy": float((prediction == y).mean()),
        "macro_f1": float(macro_f1(y, p)),
        "f1": dict(zip(STATES, f1_score(y, prediction, average=None, labels=range(4), zero_division=0).tolist())),
        "log_loss": float(log_loss(y, p, labels=range(4))),
        "selective_error_by_budget": risk,
        "aurc": float((np.cumsum(wrong) / np.arange(1, len(y) + 1)).mean()),
    }


def aggregate(runs: list) -> dict:
    result = {}
    for key, value in runs[0].items():
        if isinstance(value, dict):
            result[key] = aggregate([r[key] for r in runs])
        else:
            values = np.array([r[key] for r in runs])
            result[key] = {"mean": round(float(values.mean()), 4),
                           "sd": round(float(values.std(ddof=1)), 4) if len(values) > 1 else None}
    return result


def bootstrap_scores(y, predictions, draws):
    """Her yeniden örnekleme için seed ortalamalı (macro-F1, doğruluk)."""
    f1, accuracy = np.zeros(len(draws)), np.zeros(len(draws))
    for prediction in predictions:
        cell = y * 4 + prediction
        for i, draw in enumerate(draws):
            m = np.bincount(cell[draw], minlength=16).reshape(4, 4)
            hit = np.diag(m)
            f1[i] += (2 * hit / np.maximum(m.sum(0) + m.sum(1), 1)).mean()
            accuracy[i] += hit.sum() / m.sum()
    return f1 / len(predictions), accuracy / len(predictions)


def product(t, v):
    return np.stack([t[:, 1] * v[:, 1], t[:, 1] * v[:, 0], t[:, 0] * v[:, 1], t[:, 0] * v[:, 0]], axis=1)


def analyse(frame, y, models):
    """Model ölçütleri, eşleştirilmiş farklar ve bootstrap skorları; geliştirme ve test için ortaktır."""
    disagree = (frame["text_info"] != frame["image_info"]).to_numpy()
    entries, differences = {}, {}
    for name, runs in models.items():
        entry = aggregate([evaluate(y, p) for p in runs])
        entry["accuracy_agree"] = round(float(np.mean([(p.argmax(1) == y)[~disagree].mean() for p in runs])), 4)
        entry["accuracy_disagree"] = round(float(np.mean([(p.argmax(1) == y)[disagree].mean() for p in runs])), 4)
        entry["confusion_mean"] = np.mean([confusion_matrix(y, p.argmax(1), labels=range(4)) for p in runs], axis=0).round(1).tolist()
        entries[name] = entry

    clusters = [np.flatnonzero(frame["sha256"] == s) for s in frame["sha256"].unique()]
    generator = np.random.default_rng(13)
    draws = [np.concatenate([clusters[c] for c in generator.integers(len(clusters), size=len(clusters))])
             for _ in range(BOOTSTRAPS)]
    scores = {n: bootstrap_scores(y, [p.argmax(1) for p in models[n]], draws)
              for n in ("mlp_text", "mlp_image", "mlp_joint", "lr_text", "lr_image", "lr_joint", "independent_product")}
    for a, b in (("mlp_joint", "mlp_text"), ("mlp_joint", "mlp_image"), ("lr_joint", "lr_text"), ("lr_joint", "lr_image"),
                 ("mlp_joint", "lr_joint"), ("mlp_joint", "independent_product")):
        entry = {}
        for metric, index in (("macro_f1", 0), ("accuracy", 1)):
            difference = scores[a][index] - scores[b][index]
            point = entries[a][metric]["mean"] - entries[b][metric]["mean"]
            entry[metric] = {"difference": round(point, 4),
                             "ci95": [round(float(q), 4) for q in np.percentile(difference, [2.5, 97.5])]}
        differences[f"{a} - {b}"] = entry
    return entries, differences, scores


def main() -> None:
    dev, _ = load("dev")
    y_dev = dev["state"].map(STATES.index).to_numpy()
    train, _ = load("train")
    y = train["state"].map(STATES.index).to_numpy()

    jobs = [("lr", i, "state", c, k, None) for i in INPUTS for c in LR_GRID for k in range(FOLDS)]
    jobs += [("mlp", i, "state", s, k, None) for i in INPUTS for s in MLP_GRID for k in range(FOLDS)]
    jobs += [("lr", i, l, c, k, None) for i, l in (("text", "text_info"), ("image", "image_info"))
             for c in LR_GRID for k in range(FOLDS)]

    with ProcessPoolExecutor(max_workers=4, initializer=start_worker) as pool:
        oof = {}
        for job, held, p in pool.map(cv_job, jobs):
            key = job[:4]
            if key not in oof:
                oof[key] = np.full((len(p), len(y), p.shape[2]), np.nan, dtype=np.float32)
            oof[key][:, held] = p

        chosen = {}
        for (family, inputs, label, setting), p in oof.items():
            truth = y if label == "state" else (train[label] == "informative").to_numpy().astype(int)
            scores = [log_loss(truth, q, labels=range(q.shape[1])) for q in p]
            best = int(np.argmin(scores))
            name = (family, inputs, label)
            if name not in chosen or scores[best] < chosen[name]["cv_log_loss"]:
                chosen[name] = {"setting": setting, "epochs": best + 1 if family == "mlp" else None,
                                "cv_log_loss": float(scores[best]), "oof": p[best]}

        finals = [(f, i, l, c["setting"], s, c["epochs"]) for (f, i, l), c in chosen.items()
                  for s in (SEEDS if f == "mlp" else SEEDS[:1])]
        fitted = {}
        for job, p in pool.map(final_job, finals):
            fitted.setdefault(job[:3], []).append(p)

    prior = np.bincount(y, minlength=4) / len(y)
    models = {
        "majority": [np.tile(prior, (len(y_dev), 1))],
        "independent_product": [product(fitted["lr", "text", "text_info"][0], fitted["lr", "image", "image_info"][0])],
        **{f"{f}_{i}": fitted[f, i, "state"] for f in ("lr", "mlp") for i in INPUTS},
    }
    train_oof = {
        "independent_product": product(chosen["lr", "text", "text_info"]["oof"], chosen["lr", "image", "image_info"]["oof"]),
        **{f"{f}_{i}": chosen[f, i, "state"]["oof"] for f in ("lr", "mlp") for i in INPUTS},
    }
    assert all(np.isfinite(p).all() for p in train_oof.values())

    entries, differences, _ = analyse(dev, y_dev, models)
    for name, p in train_oof.items():
        entries[name]["cv_macro_f1"] = round(float(macro_f1(y, p)), 4)
    disagree = (dev["text_info"] != dev["image_info"]).to_numpy()
    report = {"train_posts": len(y), "dev_posts": len(y_dev), "dev_disagreements": int(disagree.sum()),
              "seeds": SEEDS, "models": entries, "dev_differences": differences}
    report["settings"] = {"_".join(k): {"setting": c["setting"], "epochs": c["epochs"], "cv_log_loss": round(c["cv_log_loss"], 4)} for k, c in chosen.items()}

    np.savez(DATA / "processed" / "e1_e2_predictions.npz",
             dev_id=dev["image_id"].to_numpy(dtype=str), train_id=train["image_id"].to_numpy(dtype=str),
             **{f"dev_{n}": np.stack(r) for n, r in models.items()}, **{f"oof_{n}": p for n, p in train_oof.items()})
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (ROOT / "results" / "e1_e2_dev.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
