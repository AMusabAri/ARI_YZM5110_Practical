"""Yerel demo: bir metin ve görsel alır, kanıt durumunu, hata riskini ve yönlendirmeyi gösterir.

Kayıtlı sistemi (scripts/14_measure_resources.py çıktısı) değiştirmeden kullanır. İnternet gerekmez, yalnızca bu bilgisayardan açılır.
Örnekler geliştirme kümesinden elle seçildi; temsili bir örneklem değildir.

Kullanım: python scripts/18_demo.py [--port 8000] [--no-browser]
"""

import argparse
import base64
import importlib.util
import io
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r, c = _module("e4", "09_run_e4.py"), _module("corrupt", "08_corrupt_features.py")
m, e, f = r.m, r.e, c.f
EXAMPLES = [("917820560763183106_0", "1 Typical post"), ("922852523966386176_0", "2 Uncertain post"), ("913373637130022914_0", "3 Failure case")]
CONDITIONS = ["clean", "blur_1", "blur_2", "blur_3", "lowres_3", "jpeg_3", "truncate_50", "truncate_25", "no_image", "no_text"]
MAX_BYTES = 15 * 1024 * 1024


class Demo:
    def __init__(self):
        self.clip = c.CLIPModel.from_pretrained(f.MODEL, use_safetensors=False).eval()
        self.processor = c.CLIPProcessor.from_pretrained(f.MODEL)
        self.system = joblib.load(e.DATA / "models" / "system.joblib")
        posts = pd.read_csv(e.DATA / "processed" / "posts.csv", dtype=str, keep_default_na=False).set_index("image_id")
        self.examples = []
        for key, title in EXAMPLES:
            row = posts.loc[key]
            assert row["split"] == "dev"
            image = (e.DATA / "raw" / row["image_path"]).read_bytes()
            self.examples.append({"title": title, "text": f.clean(row["tweet_text"]), "label": row["state"],
                                  "image": "data:image/jpeg;base64," + base64.b64encode(image).decode()})
        self.lock = threading.Lock()

    def encode(self, text, image):
        out = {}
        with torch.inference_mode():
            if text:
                tokens = self.processor.tokenizer([text], return_tensors="pt", truncation=True, max_length=77)
                out["text"] = r.unit(f.tensor(self.clip.get_text_features(**tokens)).numpy())
            if image is not None:
                pixels = self.processor.image_processor(images=[image], return_tensors="pt")["pixel_values"]
                out["image"] = r.unit(f.tensor(self.clip.get_image_features(pixel_values=pixels)).numpy())
        return out

    def predict(self, text, image, condition="clean"):
        start = time.perf_counter()
        text = f.clean(text) if condition != "no_text" else ""
        image = None if condition == "no_image" else image
        if condition in c.TEXT and text:
            text = c.truncate(text, c.TEXT[condition])
        if condition in c.IMAGE and image is not None:
            image = c.IMAGE[condition](c.shorter(image, 448))
        x = self.encode(text, image)
        if not x:
            raise ValueError("Give a text, an image, or both.")
        heads = {k: self.system["heads"][k].predict_proba(v) for k, v in x.items()}
        out = {"heads": {k: float(v[0, 1]) for k, v in heads.items()}, "threshold": self.system["threshold"], "used_text": text}
        if len(x) == 2:
            base = self.system["base"].predict_proba(np.concatenate([x["text"], x["image"]], axis=1))
            similarity = (x["text"] * x["image"]).sum(axis=1) / 512
            columns = m.describe(base, e.product(heads["text"], heads["image"]), similarity)
            risk = float(self.system["gate"].predict_proba(m.matrix(columns, r.METHODS["D5"]))[0, 1])
            out.update(mode="both", state=e.STATES[int(base.argmax())], probabilities=dict(zip(e.STATES, map(float, base[0]))),
                       disagreement=float(columns["js_heads"][0]), similarity=float(similarity[0]))
        else:
            # E4'teki kural: eksik modalitede kalan başlık karar verir, risk 1 - güven olur.
            key, p = next((k, v[0]) for k, v in heads.items())
            risk = float(1 - p.max())
            out.update(mode=key, state="informative" if p[1] >= 0.5 else "not_informative")
        out.update(risk=risk, route="human" if risk >= out["threshold"] else "automatic")
        if image is not None:
            shown, buffer = image.copy(), io.BytesIO()
            shown.thumbnail((900, 900))
            shown.save(buffer, "JPEG", quality=90)
            out["shown_image"] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        out["ms"] = round((time.perf_counter() - start) * 1000)
        return out


def handler(demo):
    page = (ROOT / "scripts" / "demo.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(page, "text/html")
            elif self.path == "/examples":
                self.reply(json.dumps(demo.examples).encode())
            else:
                self.reply(b"{}", status=404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.path != "/predict" or size > MAX_BYTES:
                    raise ValueError("The image is too large (limit: about 10 MB).")
                body = json.loads(self.rfile.read(size))
                if body["condition"] not in CONDITIONS:
                    raise ValueError("Unknown condition.")
                image = None
                if body.get("image"):
                    image = Image.open(io.BytesIO(base64.b64decode(body["image"].split(",", 1)[1]))).convert("RGB")
                with demo.lock:
                    result = demo.predict(body.get("text", ""), image, body["condition"])
                self.reply(json.dumps(result).encode())
            except (ValueError, KeyError, IndexError, OSError) as error:
                self.reply(json.dumps({"error": str(error) or "The input could not be read."}).encode(), status=400)

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    print("Loading CLIP and the trained system...", flush=True)
    demo = Demo()
    demo.predict(demo.examples[0]["text"], None)  # ısınma
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(demo))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Demo ready: {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
