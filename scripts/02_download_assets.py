"""CrisisMMD görsellerini ve CLIP ViT-B/32 modelini sabit sürümlerden indirir. Yarıda kalırsa kaldığı yerden sürer.

18 bin küçük dosyada dosya başına oturum açmak yavaş olduğu için görseller Xet gruplarıyla alınır.
Her görsel, depodaki SHA-256 değeriyle denetlenir.

Kullanım: python scripts/02_download_assets.py   (yaklaşık 2,5 GB)
"""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from hf_xet import XetFileInfo
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import _xet

DATA = Path(os.environ.get("YZM5110_DATA", Path.home() / "yzm5110-data"))
REPO = "QCRI/CrisisMMD"
DATASET_REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
TOKEN_URL = f"https://huggingface.co/api/datasets/{REPO}/xet-read-token/{DATASET_REVISION}"
CHUNK = 1000


def intact(file) -> bool:
    path = DATA / "raw" / file.path
    if not path.is_file() or path.stat().st_size != file.size:
        return False
    return file.lfs is None or hashlib.sha256(path.read_bytes()).hexdigest() == file.lfs.sha256


def pending(files: list) -> list:
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [f for f, ok in zip(files, pool.map(intact, files)) if not ok]


def download_group(files: list) -> None:
    info = _xet.refresh_xet_connection_info(
        file_data=_xet.XetFileData(file_hash=files[0].xet_hash, refresh_route=TOKEN_URL), headers={})
    with _xet.get_xet_session().new_file_download_group(
        endpoint=info.endpoint, token=info.access_token, token_expiry_unix_secs=info.expiration_unix_epoch,
        token_refresh_url=TOKEN_URL, token_refresh_headers={},
    ) as group:
        for file in files:
            path = DATA / "raw" / file.path
            path.parent.mkdir(parents=True, exist_ok=True)
            group.start_download_file(XetFileInfo(file.xet_hash, file.size), str(path))


def main() -> None:
    snapshot_download("openai/clip-vit-base-patch32", revision=CLIP_REVISION,
                      local_dir=DATA / "models" / "clip-vit-base-patch32",
                      allow_patterns=["*.json", "merges.txt", "pytorch_model.bin"])

    posts = pd.read_csv(DATA / "processed" / "posts.csv", dtype=str)
    wanted = set(posts["image_path"])
    tree = HfApi().list_repo_tree(REPO, path_in_repo="data_image", recursive=True,
                                  revision=DATASET_REVISION, repo_type="dataset")
    files = [f for f in tree if f.path in wanted]
    print(f"Depoda bulunan görsel: {len(files)}/{len(wanted)}", flush=True)

    todo = pending(files)
    grouped = [f for f in todo if f.xet_hash]
    for start in range(0, len(grouped), CHUNK):
        download_group(grouped[start:start + CHUNK])
        print(f"{min(start + CHUNK, len(grouped))}/{len(grouped)}", flush=True)
    for file in (f for f in todo if not f.xet_hash):
        hf_hub_download(REPO, file.path, repo_type="dataset", revision=DATASET_REVISION, local_dir=DATA / "raw")

    broken = [f.path for f in pending(files)]
    missing = sorted(wanted - {f.path for f in files})
    print(f"Depoda olmayan: {len(missing)}, bozuk veya eksik: {len(broken)}")
    if broken or missing:
        raise SystemExit("\n".join((missing + broken)[:20]))


if __name__ == "__main__":
    main()
