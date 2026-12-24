"""E4 için bozulmuş girdilerin CLIP vektörlerini çıkarır. Varsayılan: geliştirme kümesinden 1000 sabit paylaşım.

Görseller önce kısa kenarı 448 piksele indirilir; "resized" koşulu bu adımın tek başına etkisini ölçer.
Kullanım: python scripts/08_corrupt_features.py [--split dev] [--limit 1000]
"""

import argparse
import importlib.util
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

_spec = importlib.util.spec_from_file_location("features", Path(__file__).with_name("05_extract_features.py"))
f = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f)
DATA, BATCH = f.DATA, 8


def shorter(image: Image.Image, side: int) -> Image.Image:
    ratio = side / min(image.size)
    return image.resize([max(1, round(s * ratio)) for s in image.size], Image.Resampling.BICUBIC)


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


IMAGE = {"resized": lambda im: im}
for level, (radius, side, quality) in enumerate(((0.01, 64, 20), (0.03, 32, 10), (0.06, 16, 5)), 1):
    IMAGE[f"blur_{level}"] = lambda im, r=radius: im.filter(ImageFilter.GaussianBlur(r * min(im.size)))
    IMAGE[f"lowres_{level}"] = lambda im, s=side: shorter(im, s).resize(im.size, Image.Resampling.BICUBIC)
    IMAGE[f"jpeg_{level}"] = lambda im, q=quality: jpeg(im, q)


def truncate(text: str, share: float) -> str:
    words = text.split()
    return " ".join(words[:max(1, int(len(words) * share))])


TEXT = {"truncate_50": 0.5, "truncate_25": 0.25}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    torch.set_num_threads(psutil.cpu_count(logical=False))
    model = CLIPModel.from_pretrained(f.MODEL, use_safetensors=False).eval()
    processor = CLIPProcessor.from_pretrained(f.MODEL)
    processed = DATA / "processed"
    posts = pd.read_csv(processed / "posts.csv", dtype=str)
    excluded = set(pd.read_csv(processed / "image_exclusions.csv", dtype=str)["image_id"])
    posts = posts[(posts["split"] == args.split) & ~posts["image_id"].isin(excluded)]
    if args.limit < len(posts):
        posts = posts.sample(args.limit, random_state=13)
    texts = [f.clean(t) for t in posts["tweet_text"]]

    def load(paths):
        images = []
        for path in paths:
            with Image.open(DATA / "raw" / path) as image:
                images.append(shorter(image.convert("RGB"), 448))
        return processor.image_processor(images=[fn(im) for fn in IMAGE.values() for im in images],
                                         return_tensors="pt")["pixel_values"], len(images)

    out = {name: [] for name in [*IMAGE, *TEXT]}
    paths = posts["image_path"].tolist()
    batches = [paths[i:i + BATCH] for i in range(0, len(paths), BATCH)]
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pool:
        for step, (pixels, n) in enumerate(pool.map(load, batches), 1):
            vectors = f.tensor(model.get_image_features(pixel_values=pixels)).numpy()
            for k, name in enumerate(IMAGE):
                out[name].append(vectors[k * n:(k + 1) * n])
            if step % 25 == 0:
                print(f"{min(step * BATCH, len(paths))}/{len(paths)}", flush=True)
        for name, share in TEXT.items():
            for i in range(0, len(texts), 32):
                inputs = processor.tokenizer([truncate(t, share) for t in texts[i:i + 32]], return_tensors="pt",
                                             padding=True, truncation=True, max_length=77)
                out[name].append(f.tensor(model.get_text_features(**inputs)).numpy())
    vectors = {k: np.concatenate(v) for k, v in out.items()}
    assert all(np.isfinite(v).all() and len(v) == len(posts) for v in vectors.values())
    np.savez(DATA / "features" / f"corrupt_{args.split}.npz", image_id=posts["image_id"].to_numpy(dtype=str), **vectors)
    print("tamamlandı", len(posts), flush=True)


if __name__ == "__main__":
    main()
