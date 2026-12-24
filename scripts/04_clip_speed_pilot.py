"""Donuk CLIP ViT-B/32'nin bu bilgisayardaki hızını 200 geliştirme paylaşımında ölçer. Eğitim yapmaz.

Kullanım: python scripts/04_clip_speed_pilot.py
"""

import json
import os
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))
MODEL = DATA / "models" / "clip-vit-base-patch32"
SEED, SAMPLE, WARMUP, BATCH = 13, 200, 20, 16


def clean(text: str) -> str:
    return " ".join(re.sub(r"http\S+", "", text).split())


def tensor(output) -> torch.Tensor:
    """transformers 4 tensör, 5 ise çıktı nesnesi döndürebilir."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def summary(seconds: list) -> dict:
    ms = np.array(seconds) * 1000
    return {"median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(psutil.cpu_count(logical=False))
    posts = pd.read_csv(DATA / "processed" / "posts.csv", dtype=str)
    sample = posts[posts["split"] == "dev"].sample(SAMPLE, random_state=SEED)
    texts = [clean(t) for t in sample["tweet_text"]]
    paths = [DATA / "raw" / p for p in sample["image_path"]]

    start = time.perf_counter()
    model = CLIPModel.from_pretrained(MODEL, use_safetensors=False).eval()
    processor = CLIPProcessor.from_pretrained(MODEL)
    load_seconds = time.perf_counter() - start

    def encode_images(batch) -> torch.Tensor:
        images = [Image.open(p).convert("RGB") for p in batch]
        return tensor(model.get_image_features(**processor(images=images, return_tensors="pt")))

    def encode_texts(batch) -> torch.Tensor:
        return tensor(model.get_text_features(
            **processor(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=77)))

    timing = {"image": [], "text": [], "post": []}
    with torch.inference_mode():
        for i in range(WARMUP):
            encode_images([paths[i]]), encode_texts([texts[i]])
        for path, text in zip(paths, texts):
            t0 = time.perf_counter()
            encode_images([path])
            t1 = time.perf_counter()
            encode_texts([text])
            t2 = time.perf_counter()
            timing["image"].append(t1 - t0)
            timing["text"].append(t2 - t1)
            timing["post"].append(t2 - t0)

        start = time.perf_counter()
        images, words = [], []
        for i in range(0, SAMPLE, BATCH):
            images.append(encode_images(paths[i:i + BATCH]))
            words.append(encode_texts(texts[i:i + BATCH]))
        batch_seconds = time.perf_counter() - start

    v = torch.nn.functional.normalize(torch.cat(images), dim=1)
    t = torch.nn.functional.normalize(torch.cat(words), dim=1)
    similarity = v @ t.T
    lengths = [len(ids) for ids in processor.tokenizer([clean(x) for x in posts["tweet_text"]])["input_ids"]]
    per_post = batch_seconds / SAMPLE

    report = {
        "cpu": platform.processor(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "sample": SAMPLE,
        "model_load_seconds": round(load_seconds, 1),
        "parameters_million": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "embedding_dim": v.shape[1],
        "single": {k: summary(s) for k, s in timing.items()},
        "batch_size": BATCH,
        "batch_posts_per_second": round(1 / per_post, 1),
        "estimated_minutes_all_posts": round(per_post * len(posts) / 60, 1),
        "peak_ram_gb": round(psutil.Process().memory_info().peak_wset / 2**30, 2),
        "matched_similarity": round(float(similarity.diag().mean()), 4),
        "mismatched_similarity": round(float((similarity.sum() - similarity.diag().sum()) / (SAMPLE * (SAMPLE - 1))), 4),
        "texts_over_77_tokens": int(sum(n > 77 for n in lengths)),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (ROOT / "results" / "clip_speed_pilot.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
