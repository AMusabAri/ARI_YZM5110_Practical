"""Eğitim ve geliştirme görsellerinin netliğini, ayrıca E4'teki bozulmuş görsellerinkini ölçer. Test okunmaz.

Kullanım: python scripts/11_image_sharpness.py
"""

import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_spec = importlib.util.spec_from_file_location("corrupt", Path(__file__).with_name("08_corrupt_features.py"))
c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c)
DATA = c.DATA


def sharpness(image: Image.Image) -> tuple[float, float]:
    """(kontrasta göre normalize, ham) Laplace varyansı; kısa kenar 224 piksel."""
    g = np.asarray(c.shorter(image, 224).convert("L"), dtype=np.float64)
    laplace = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return laplace.var() / (g.var() + 1.0), laplace.var()


def measure(job):
    path, corrupted = job
    with Image.open(DATA / "raw" / path) as image:
        image = c.shorter(image.convert("RGB"), 448)
    return [sharpness(fn(image)) for fn in (c.IMAGE.values() if corrupted else [c.IMAGE["resized"]])]


def main() -> None:
    posts = pd.read_csv(DATA / "processed" / "posts.csv", dtype=str)
    posts = posts[posts["split"].isin(["train", "dev"])].set_index("image_id")
    subset = np.load(DATA / "features" / "corrupt_dev.npz")["image_id"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        clean = list(pool.map(measure, [(p, False) for p in posts["image_path"]], chunksize=32))
        corrupted = list(pool.map(measure, [(p, True) for p in posts.loc[subset, "image_path"]], chunksize=8))
    corrupted = np.array(corrupted)
    assert np.isfinite(corrupted).all() and np.isfinite(clean).all()
    np.savez(DATA / "features" / "sharpness.npz", image_id=posts.index.to_numpy(dtype=str), clean=np.array(clean)[:, 0],
             corrupt_id=subset, **{name: corrupted[:, k] for k, name in enumerate(c.IMAGE)})
    print("tamamlandı", len(posts), len(subset))


if __name__ == "__main__":
    main()
