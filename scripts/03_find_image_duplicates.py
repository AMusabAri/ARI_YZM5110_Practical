"""Bölümler arasında tekrarlanan görselleri bulur ve eğitim/geliştirme dışlama listesini yazar.

Aynı dosya SHA-256 ile, yeniden boyutlanmış veya sıkıştırılmış kopya 64 bit pHash ile aranır.
Test kümesine dokunulmaz: eğitimden dev/test kopyaları, dev'den test kopyaları çıkarılır.

Kullanım: python scripts/03_find_image_duplicates.py
"""

import hashlib
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))
MAX_DISTANCE = 8  # uzaklık başına 4 çift gözle denetlendi: 8e kadar kopya veya aynı şablon, 10da alakasız çiftler var
MIN_STD = 5.0     # neredeyse düz görsellerde pHash güvenilmez, yalnız SHA-256 kullanılır


def describe(path: str) -> tuple:
    data = (DATA / "raw" / path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as image:
            size = image.size
            image.draft("L", (256, 256))
            gray = image.convert("L")
            return path, digest, str(imagehash.phash(gray)), float(np.asarray(gray).std()), *size, ""
    except Exception as error:  # bozuk dosya raporlanır, tarama durmaz
        return path, digest, "", 0.0, 0, 0, repr(error)


def distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.bitwise_count(left[:, None] ^ right[None, :])


def nearest(frame: pd.DataFrame, source: str, targets: tuple) -> pd.DataFrame:
    """Kaynak bölümdeki her görsel için hedef bölümlerdeki en yakın görsel."""
    a = frame[frame["split"] == source].reset_index(drop=True)
    b = frame[frame["split"].isin(targets)].reset_index(drop=True)
    best, index = np.full(len(a), 65), np.zeros(len(a), dtype=int)
    codes_b = b["code"].to_numpy(dtype=np.uint64)
    flat_b = ~b["usable"].to_numpy()
    for start in range(0, len(a), 1000):
        block = distances(a["code"].to_numpy(dtype=np.uint64)[start:start + 1000], codes_b).astype(int)
        block[:, flat_b] = 65
        block[~a["usable"].to_numpy()[start:start + 1000]] = 65
        index[start:start + 1000] = block.argmin(axis=1)
        best[start:start + 1000] = block.min(axis=1)
    first = b.drop_duplicates("sha256").set_index("sha256")
    exact = a["sha256"].isin(first.index)
    match = b.iloc[index].reset_index(drop=True)
    result = pd.DataFrame({
        "image_id": a["image_id"], "image_path": a["image_path"], "split": source,
        "exact": exact, "distance": np.where(exact, 0, best),
        "match_path": match["image_path"], "match_split": match["split"],
    })
    result.loc[exact, "match_path"] = first.loc[a.loc[exact, "sha256"], "image_path"].to_numpy()
    result.loc[exact, "match_split"] = first.loc[a.loc[exact, "sha256"], "split"].to_numpy()
    return result


def main() -> None:
    posts = pd.read_csv(DATA / "processed" / "posts.csv", dtype=str)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(describe, posts["image_path"], chunksize=64))
    columns = ["image_path", "sha256", "phash", "std", "width", "height", "error"]
    hashes = pd.DataFrame(rows, columns=columns)
    frame = posts.merge(hashes, on="image_path", validate="one_to_one")
    frame["usable"] = (frame["std"] >= MIN_STD) & (frame["phash"] != "")
    frame["code"] = [int(h or "0", 16) for h in frame["phash"]]

    train = nearest(frame, "train", ("dev", "test"))
    dev = nearest(frame, "dev", ("test",))
    pairs = pd.concat([train, dev], ignore_index=True)
    pairs["exclude"] = pairs["exact"] | (pairs["distance"] <= MAX_DISTANCE)

    same = frame.groupby("sha256").agg(n=("image_id", "size"), labels=("image_info", "nunique"))
    repeated = same[same["n"] > 1]
    test = frame[frame["split"] == "test"]
    report = {
        "images": len(frame),
        "unreadable": int((frame["error"] != "").sum()),
        "nearly_flat": int(((frame["std"] < MIN_STD) & (frame["error"] == "")).sum()),
        "max_distance": MAX_DISTANCE,
        "exact_groups_anywhere": len(repeated),
        "exact_groups_with_conflicting_image_labels": int((repeated["labels"] > 1).sum()),
        "test_images_sharing_a_file": int(test["sha256"].duplicated(keep=False).sum()),
    }
    for name, part in (("train_vs_dev_test", train), ("dev_vs_test", dev)):
        selected = part["exact"] | (part["distance"] <= MAX_DISTANCE)
        report[name] = {
            "exact": int(part["exact"].sum()),
            "excluded": int(selected.sum()),
            "by_distance": {str(d): int((part["distance"] == d).sum()) for d in range(0, 13)},
        }

    processed = DATA / "processed"
    frame.drop(columns=["tweet_text", "code"]).to_csv(processed / "image_hashes.csv", index=False)
    pairs[pairs["distance"] <= 12].to_csv(processed / "image_near_pairs.csv", index=False)
    pairs[pairs["exclude"]].to_csv(processed / "image_exclusions.csv", index=False)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (ROOT / "results" / "image_duplicates.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
