"""E8: eğitilmiş sistemi tek dosyada saklar; gecikme, bellek, işlemci süresi ve boyutunu ölçer.

Her kurulum ayrı bir süreçte çalışır ki en yüksek bellek karışmasın. Tekli girdi: 20 ısınma, 200 ölçüm.
Paylaşımlar geliştirme kümesinden seed 13 ile seçilir; süreye görsel dosyasını diskten okumak dahildir.
Ölçüm sırasında bilgisayarda başka ağır iş çalışmamalıdır.

Kullanım: python scripts/14_measure_resources.py
"""

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e4", ROOT / "scripts" / "09_run_e4.py")
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
m, e = r.m, r.e
BUNDLE = e.DATA / "models" / "system.joblib"
CLIP = e.DATA / "models" / "clip-vit-base-patch32"
WARMUP, MEASURED = 20, 200


def build() -> dict:
    """Sistemi eğitir, saklar ve kayıtlı test skorlarını yeniden ürettiğini denetler."""
    system = r.System()
    dev, x = e.load("dev")
    risk = system(x["text"], x["image"])[1]["D5"]
    bundle = {"base": system.base, "heads": system.heads, "gate": system.gates["D5"],
              "threshold": float(np.sort(risk)[len(risk) - round(0.2 * len(risk))])}
    joblib.dump(bundle, BUNDLE)

    saved = np.load(e.DATA / "processed" / "test_scores.npz")
    frame, x = e.load("test", allow_test=True)
    assert (frame["image_id"].to_numpy(dtype=str) == saved["image_id"]).all()
    base, columns, _ = system.features(x["text"], x["image"])
    again = joblib.load(BUNDLE)
    assert np.allclose(base, saved["base"], atol=1e-3)
    assert np.allclose(again["gate"].predict_proba(m.matrix(columns, r.METHODS["D5"]))[:, 1], saved["D5"][0], atol=1e-3)

    def size(model):
        return int(model.coef_.size + model.intercept_.size)

    return {"trained_parameters": {"joint_classifier": size(system.base),
                                   "unimodal_heads": sum(size(h) for h in system.heads.values()),
                                   "deferral_module": size(system.gates["D5"][-1])},
            "trained_system_kb": round(BUNDLE.stat().st_size / 1024, 1)}


def measure(mode: str) -> dict:
    """mode: text, image veya full."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor, CLIPTextModelWithProjection, CLIPVisionModelWithProjection

    torch.set_num_threads(psutil.cpu_count(logical=False))
    process = psutil.Process()
    before = process.memory_info().rss
    start = time.perf_counter()
    kind = {"text": CLIPTextModelWithProjection, "image": CLIPVisionModelWithProjection, "full": CLIPModel}[mode]
    clip = kind.from_pretrained(CLIP, use_safetensors=False).eval()
    processor = CLIPProcessor.from_pretrained(CLIP)
    bundle = joblib.load(BUNDLE)
    load_seconds = time.perf_counter() - start

    def vector(output, name):
        if isinstance(output, torch.Tensor):
            return output.numpy()
        projected = getattr(output, f"{name}_embeds", None)
        return (projected if projected is not None else output.pooler_output).numpy()

    def encode(name, inputs):
        if mode == "full":
            return r.unit(vector(getattr(clip, f"get_{name}_features")(**inputs), name))
        return r.unit(vector(clip(**inputs), name))

    def run(text, path):
        marks, vectors = [time.perf_counter()], {}
        if mode != "text":
            with Image.open(e.DATA / "raw" / path) as image:
                pixels = processor.image_processor(images=[image.convert("RGB")], return_tensors="pt")
        marks.append(time.perf_counter())
        if mode != "text":
            vectors["image"] = encode("image", {"pixel_values": pixels["pixel_values"]})
        marks.append(time.perf_counter())
        if mode != "image":
            clean = " ".join(e.re.sub(r"http\S+", "", text).split())
            tokens = processor.tokenizer([clean], return_tensors="pt", truncation=True, max_length=77)
            vectors["text"] = encode("text", dict(tokens))
        marks.append(time.perf_counter())
        if mode == "full":
            base = bundle["base"].predict_proba(np.concatenate([vectors["text"], vectors["image"]], axis=1))
            marks.append(time.perf_counter())
            product = e.product(*(bundle["heads"][k].predict_proba(vectors[k]) for k in ("text", "image")))
            similarity = (vectors["text"] * vectors["image"]).sum(axis=1) / 512
            columns = m.describe(base, product, similarity)
            bundle["gate"].predict_proba(m.matrix(columns, r.METHODS["D5"]))
        else:
            bundle["heads"][mode].predict_proba(vectors[mode])
            marks.append(time.perf_counter())
        marks.append(time.perf_counter())
        return np.diff(marks) * 1000

    posts = pd.read_csv(e.DATA / "processed" / "posts.csv", dtype=str, keep_default_na=False)
    posts = posts[posts["split"] == "dev"].sample(WARMUP + MEASURED, random_state=13)
    rows = list(zip(posts["tweet_text"], posts["image_path"]))
    with torch.inference_mode():
        for row in rows[:WARMUP]:
            run(*row)
        cpu = process.cpu_times()
        steps = np.array([run(*row) for row in rows[WARMUP:]])
        after = process.cpu_times()
    total = steps.sum(axis=1)
    names = ["image_read_and_preprocess", "image_encoder", "text_encoder", "classifier", "deferral_module"]
    return {
        "latency_ms": {"median": round(float(np.median(total)), 1), "p95": round(float(np.percentile(total, 95)), 1),
                       "mean": round(float(total.mean()), 1)},
        "step_median_ms": {k: round(float(v), 2) for k, v in zip(names, np.median(steps, axis=0))},
        "cpu_seconds_per_post": round((after.user + after.system - cpu.user - cpu.system) / MEASURED, 3),
        "peak_memory_gb": round(process.memory_info().peak_wset / 1024**3, 2),
        "memory_before_models_gb": round(before / 1024**3, 2),
        "load_seconds": round(load_seconds, 1),
        "clip_parameters": sum(p.numel() for p in clip.parameters()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["build", "text", "image", "full"])
    mode = parser.parse_args().mode
    if mode:
        print(json.dumps(build() if mode == "build" else measure(mode)))
        return

    def child(name):
        # Kayıtlı sonuçlar tek BLAS iş parçacığıyla üretildi; farklı sayı çözücüyü biraz farklı noktada durdurur.
        single = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"} if name == "build" else {}
        run = subprocess.run([sys.executable, "-W", "ignore", __file__, "--mode", name], capture_output=True, text=True,
                             encoding="utf-8", env={**os.environ, **single})
        assert run.returncode == 0, run.stderr[-3000:]
        return json.loads(run.stdout.strip().splitlines()[-1])

    built = child("build")
    # Sıra etkisini görmek için her kurulum iki kez, ters sırayla ölçülür.
    order = ["text", "image", "full", "full", "image", "text"]
    runs = {}
    for name in order:
        runs.setdefault(name, []).append(child(name))
    report = {"cpu": platform.processor(), "physical_cores": psutil.cpu_count(logical=False),
              "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1), "gpu": None,
              "warmup": WARMUP, "measured": MEASURED, **built,
              "clip_file_mb": round((CLIP / "pytorch_model.bin").stat().st_size / 1024**2, 1), "runs": runs}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (ROOT / "results" / "resources.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
