"""Download a per-grade sample of the public coffee bean dataset from Hugging Face.

    python scripts/download_data.py --per-class 150 --out data

Source: https://huggingface.co/datasets/SamruddhK/coffee-bean-grading-dataset (MIT licence).
Images are shrunk to 1024 px on the long side to save disk and speed up feature extraction.
"""
import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

BASE = "https://huggingface.co/datasets/SamruddhK/coffee-bean-grading-dataset/resolve/main"
API = "https://huggingface.co/api/datasets/SamruddhK/coffee-bean-grading-dataset"


def list_images():
    """Real file names per grade, straight from the dataset repo (indices are not contiguous)."""
    files = [x["rfilename"] for x in requests.get(API, timeout=60).json()["siblings"]]
    out = {g: [] for g in "ABCD"}
    for f in files:
        if f.startswith("CG") and "/images/" in f:
            out[f[2]].append(f)
    return out


def fetch(job):
    grade, remote, out = job
    dest = out / grade / Path(remote).name
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        r = requests.get(f"{BASE}/{remote}", timeout=60)
        r.raise_for_status()
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        s = 1024 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return True
    except Exception as e:  # a few indices may be missing; skip them
        print(f"skip {remote}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    a = ap.parse_args()
    out, rnd = Path(a.out), random.Random(a.seed)
    jobs = []
    for g, names in list_images().items():
        picked = rnd.sample(sorted(names), min(a.per_class, len(names)))
        jobs += [(g, f, out) for f in picked]
    with ThreadPoolExecutor(a.workers) as ex:
        ok = sum(ex.map(fetch, jobs))
    print(f"Downloaded {ok}/{len(jobs)} images to {out}/")


if __name__ == "__main__":
    main()
