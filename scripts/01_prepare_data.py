"""CrisisMMD v2.0 etiketlerini indirir, birleştirir ve sayıları denetler.

Model eğitmez, görsel indirmez. Çıktılar:
  <veri klasörü>/processed/posts.csv   tweet metni içerir, repoya konmaz
  results/data_audit.json              yalnızca toplu sayılar

Kullanım: python scripts/01_prepare_data.py
Veri klasörü: YZM5110_DATA ortam değişkeni, yoksa ~/yzm5110-data
"""

import csv
import hashlib
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"
BASE = f"https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/{REVISION}/"
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))

# TSV: git blob SHA-1, JSON: LFS SHA-256. İkisi de Hugging Face API'sinden alındı.
FILES = {
    "files_individual_events/california_wildfires_final_data.tsv": "4862c47611de019eabb84fa1600cc9c7f6007918",
    "files_individual_events/hurricane_harvey_final_data.tsv": "399ae719f7f0443efbfc984803d6ddeb15b9cd59",
    "files_individual_events/hurricane_irma_final_data.tsv": "f2bb8ac85a05ad12448b4737001cc496e9bb8440",
    "files_individual_events/hurricane_maria_final_data.tsv": "78aee08fc65fd2f7c8569cea517de540c33878da",
    "files_individual_events/iraq_iran_earthquake_final_data.tsv": "b4837ad88a6861cc03289a0cde6bea106b762f55",
    "files_individual_events/mexico_earthquake_final_data.tsv": "acff9f6086ea0938ecb52505c689680d13e9e366",
    "files_individual_events/srilanka_floods_final_data.tsv": "2ffc0111107b3fa9b58d9e3af85f4273b6fa07ed",
    "informative/train.json": "7fb901ade34edf6e673dc795773cb5255eca9f77a4b4d2a4af907c2163e98ba6",
    "informative/dev.json": "a7ed9fc51c9c60eb47f621ac150170545e328c77949ded30f41cbceef416f2f7",
    "informative/test.json": "d8925da5067754c1c4e29ef33a42816a3266b9573bcefc19469391c1fb719846",
}
SPLITS = ("train", "dev", "test")
STATES = {
    ("informative", "informative"): "both",
    ("informative", "not_informative"): "text_only",
    ("not_informative", "informative"): "image_only",
    ("not_informative", "not_informative"): "neither",
}


def checksum(data: bytes, name: str) -> str:
    if name.endswith(".tsv"):
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return hashlib.sha256(data).hexdigest()


def fetch(name: str) -> None:
    path = DATA / "raw" / name
    if path.exists() and checksum(path.read_bytes(), name) == FILES[name]:
        return
    with urllib.request.urlopen(BASE + name, timeout=60) as response:
        data = response.read()
    if checksum(data, name) != FILES[name]:
        raise RuntimeError(f"Sağlama toplamı uyuşmuyor: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def normalize(text: str) -> str:
    return " ".join(re.sub(r"http\S+", "", text.lower()).split())


def load_posts() -> pd.DataFrame:
    raw = DATA / "raw"
    events = []
    for name in FILES:
        if name.endswith(".tsv"):
            frame = pd.read_csv(raw / name, sep="\t", dtype=str, quoting=csv.QUOTE_NONE,
                                keep_default_na=False, encoding="utf-8")
            frame["event"] = Path(name).name.removesuffix("_final_data.tsv")
            events.append(frame)
    labels = pd.concat(events, ignore_index=True)

    splits = []
    for split in SPLITS:
        rows = json.loads((raw / f"informative/{split}.json").read_text(encoding="utf-8"))
        splits.append(pd.DataFrame(rows).assign(split=split))
    official = pd.concat(splits, ignore_index=True)
    official["tweet_id"] = official["tweet_id"].astype(str)
    official = official.rename(columns={"label": "post_info"})

    # image_id yerine tweet_id + image_path: 905274232590004225 tweet'inde iki dosyanın image_id'si farklı.
    posts = official.merge(
        labels[["image_id", "image_path", "tweet_id", "event", "text_info", "text_info_conf", "image_info", "image_info_conf"]],
        on=["tweet_id", "image_path"], how="left", validate="one_to_one", indicator=True, suffixes=("", "_tsv"),
    )
    posts["state"] = [STATES.get(pair) for pair in zip(posts["text_info"], posts["image_info"])]
    posts["text_norm"] = posts["tweet_text"].map(normalize)
    heldout = set(posts.loc[posts["split"] != "train", "text_norm"]) - {""}
    posts["drop_from_train"] = (posts["split"] == "train") & posts["text_norm"].isin(heldout)
    posts.attrs["label_rows"] = len(labels)
    return posts


def audit(posts: pd.DataFrame) -> dict:
    tweets = {s: set(posts.loc[posts["split"] == s, "tweet_id"]) for s in SPLITS}
    texts = {s: set(posts.loc[posts["split"] == s, "text_norm"]) - {""} for s in SPLITS}
    pairs = (("train", "dev"), ("train", "test"), ("dev", "test"))
    confidence = posts[["text_info_conf", "image_info_conf"]].apply(pd.to_numeric, errors="coerce")
    text_labels = posts.groupby("tweet_id")["text_info"].nunique()

    def table(column: str) -> dict:
        counts = pd.crosstab(posts[column], posts["state"])
        return {str(k): {c: int(v) for c, v in row.items()} for k, row in counts.iterrows()}

    return {
        "revision": REVISION,
        "label_rows": posts.attrs["label_rows"],
        "posts": len(posts),
        "unmatched": int((posts["_merge"] != "both").sum()),
        "missing_state": int(posts["state"].isna().sum()),
        "image_id_mismatch": int((posts["image_id"] != posts["image_id_tsv"]).sum()),
        "event_mismatch": int((posts["event_name"] != posts["event"]).sum()),
        "tweets_with_conflicting_text_labels": int((text_labels > 1).sum()),
        "state_total": {k: int(v) for k, v in posts["state"].value_counts().items()},
        "state_by_split": table("split"),
        "state_by_event": table("event"),
        "state_by_post_label": table("post_info"),
        "tweets_by_split": {s: len(tweets[s]) for s in SPLITS},
        "tweet_overlap": {f"{a}/{b}": len(tweets[a] & tweets[b]) for a, b in pairs},
        "text_overlap": {f"{a}/{b}": len(texts[a] & texts[b]) for a, b in pairs},
        "drop_from_train": int(posts["drop_from_train"].sum()),
        "empty_text": int((posts["text_norm"] == "").sum()),
        "confidence": {
            c: {"missing": int(confidence[c].isna().sum()),
                "min": round(float(confidence[c].min()), 4),
                "median": round(float(confidence[c].median()), 4),
                "max": round(float(confidence[c].max()), 4)}
            for c in confidence
        },
    }


def main() -> None:
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, FILES))
    posts = load_posts()
    report = audit(posts)

    processed = DATA / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    keep = ["image_id", "tweet_id", "event", "split", "tweet_text", "image_path", "text_info",
            "text_info_conf", "image_info", "image_info_conf", "post_info", "state", "drop_from_train"]
    posts[keep].to_csv(processed / "posts.csv", index=False, encoding="utf-8")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (results / "data_audit.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
