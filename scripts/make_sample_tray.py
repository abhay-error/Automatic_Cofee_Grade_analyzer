"""Build the demo 'mixed tray' photo: beans cut from dataset photos of each grade, laid out on paper.

It is a composite for trying the website, not a real photo of a tray. Needs data/ to exist.

    python scripts/make_sample_tray.py --out web/samples/tray.jpg
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffee_grader.features import load_image, segment_bean, white_balance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="web/samples/tray.jpg")
    ap.add_argument("--split", default="crops/split.json", help="use only beans from this split's test set")
    ap.add_argument("--per-grade", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    W, H = 1100, 700
    canvas = np.full((H, W, 3), 236, np.uint8)
    canvas = (canvas.astype(np.float32) + np.random.default_rng(a.seed).normal(0, 2.0, canvas.shape)).clip(0, 255).astype(np.uint8)
    test_ids = {Path(p).stem for p in json.loads(Path(a.split).read_text())["test"]} if Path(a.split).exists() else set()
    beans = []
    for g in "ABCD":
        files = sorted((Path(a.data) / g).iterdir())
        if test_ids:
            files = [f for f in files if f.stem in test_ids]
        rnd.shuffle(files)
        got = 0
        for f in files:
            img = load_image(f)
            mask, c = segment_bean(img)
            if mask is None:
                continue
            img = white_balance(img, mask)
            x, y, w, h = cv2.boundingRect(c)
            beans.append((img[y:y + h, x:x + w], mask[y:y + h, x:x + w]))
            got += 1
            if got == a.per_grade:
                break
    rnd.shuffle(beans)
    cols = 4
    rows = -(-len(beans) // cols)
    cw, ch = W // cols, H // rows
    for i, (roi, m) in enumerate(beans):
        s = 150 / max(roi.shape[:2])                       # same on-screen size for every bean
        roi, m = cv2.resize(roi, None, fx=s, fy=s), cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        ang = rnd.uniform(0, 360)
        side = int(np.hypot(*roi.shape[:2])) + 4
        M = cv2.getRotationMatrix2D((roi.shape[1] / 2, roi.shape[0] / 2), ang, 1)
        M[0, 2] += side / 2 - roi.shape[1] / 2
        M[1, 2] += side / 2 - roi.shape[0] / 2
        roi = cv2.warpAffine(roi, M, (side, side), borderValue=(236, 236, 236))
        m = cv2.warpAffine(m, M, (side, side))
        cx = (i % cols) * cw + cw // 2 + rnd.randint(-20, 20)
        cy = (i // cols) * ch + ch // 2 + rnd.randint(-15, 15)
        x0, y0 = cx - side // 2, cy - side // 2
        reg = canvas[y0:y0 + side, x0:x0 + side]
        reg[m > 127] = roi[m > 127]
    cv2.imwrite(a.out, canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", a.out, len(beans), "beans")


if __name__ == "__main__":
    main()
