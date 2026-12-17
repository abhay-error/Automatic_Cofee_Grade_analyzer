"""Cut every bean out of data/<grade>/*.jpg and save a 224x224 crop plus a fixed train/val/test split.

The bean is segmented, white-balanced against its paper, and pasted on a neutral grey square, so
a transformer sees only the bean: no paper tint, no shadows, no lighting differences between
grades (the dataset has a lighting shortcut, see the README).

    python scripts/make_crops.py --data data --out crops
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffee_grader.features import bean_crop, load_image, segment_bean, white_balance  # noqa: E402

SIZE = 224


def one_crop(img):
    """Crop the largest bean, exactly as the website does at inference time."""
    mask, contour = segment_bean(img)
    if mask is None:
        return None
    return bean_crop(white_balance(img, mask), contour, SIZE)


def work(path, out):
    try:
        c = one_crop(load_image(path))
    except Exception:
        return None
    if c is None:
        return None
    dest = out / path.parent.name / (path.stem + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), c)
    return str(dest.relative_to(out)).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="crops")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    files = sorted(p for g in "ABCD" for p in (Path(a.data) / g).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    res = Parallel(n_jobs=-1)(delayed(work)(f, out) for f in files)
    ok = [r for r in res if r]
    print(f"{len(ok)}/{len(files)} beans cropped ({len(files) - len(ok)} failed segmentation)")
    labels = [r[0] for r in ok]
    tr, rest, ytr, yrest = train_test_split(ok, labels, test_size=0.30, stratify=labels, random_state=a.seed)
    va, te, _, _ = train_test_split(rest, yrest, test_size=0.50, stratify=yrest, random_state=a.seed)
    split = {"train": sorted(tr), "val": sorted(va), "test": sorted(te)}
    (out / "split.json").write_text(json.dumps(split))
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
