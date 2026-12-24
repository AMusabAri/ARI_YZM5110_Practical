"""Donuk CLIP ViT-B/32 vektörlerini bir kez çıkarır ve parça parça saklar. Yarıda kalırsa sürer.

Test kümesi varsayılan olarak işlenmez; plan dondurulduktan sonra --split test ile çıkarılır.

Kullanım: python scripts/05_extract_features.py [--split train dev]
"""

import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))
MODEL = DATA / "models" / "clip-vit-base-patch32"
BATCH, PART = 32, 1024


def clean(text: str) -> str:
    return " ".join(re.sub(r"http\S+", "", text).split())


def tensor(output) -> torch.Tensor:
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "dev"], choices=["train", "dev", "test"])
    splits = parser.parse_args().split

    torch.set_num_threads(psutil.cpu_count(logical=False))
    model = CLIPModel.from_pretrained(MODEL, use_safetensors=False).eval()
    processor = CLIPProcessor.from_pretrained(MODEL)
    posts = pd.read_csv(DATA / "processed" / "posts.csv", dtype=str)
    out = DATA / "features"
    out.mkdir(exist_ok=True)

    def load(rows: pd.DataFrame):
        images = []
        for path in rows["image_path"]:
            with Image.open(DATA / "raw" / path) as image:
                images.append(image.convert("RGB"))
        return processor(text=[clean(t) for t in rows["tweet_text"]], images=images, return_tensors="pt",
                         padding=True, truncation=True, max_length=77)

    for split in splits:
        frame = posts[posts["split"] == split].reset_index(drop=True)
        parts = []
        for start in range(0, len(frame), PART):
            path = out / f"{split}_{start:05d}.npz"
            parts.append(path)
            if path.exists():
                continue
            chunk = frame.iloc[start:start + PART]
            batches = [chunk.iloc[i:i + BATCH] for i in range(0, len(chunk), BATCH)]
            images, texts = [], []
            with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
                for inputs in pool.map(load, batches):
                    images.append(tensor(model.get_image_features(pixel_values=inputs["pixel_values"])))
                    texts.append(tensor(model.get_text_features(
                        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])))
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, image=torch.cat(images).numpy(), text=torch.cat(texts).numpy(),
                     image_id=chunk["image_id"].to_numpy(dtype=str))
            temporary.replace(path)
            print(f"{split}: {start + len(chunk)}/{len(frame)}", flush=True)

        loaded = [np.load(p) for p in parts]
        merged = {k: np.concatenate([p[k] for p in loaded]) for k in ("image", "text", "image_id")}
        assert (merged["image_id"] == frame["image_id"].to_numpy(dtype=str)).all()
        assert np.isfinite(merged["image"]).all() and np.isfinite(merged["text"]).all()
        np.savez(out / f"{split}.npz", **merged)
        print(f"{split}: tamamlandı {merged['image'].shape}", flush=True)


if __name__ == "__main__":
    main()
