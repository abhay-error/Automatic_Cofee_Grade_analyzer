"""Grade bean images from the command line.

    python predict.py bean1.jpg bean2.jpg
    python predict.py photos/ --save-overlay out/
"""
import argparse
from pathlib import Path

import cv2

from coffee_grader.model import grade_image, load_model

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description="Grade coffee bean images (A Premium, B Good, C Standard, D Defective).")
    ap.add_argument("paths", nargs="+", help="image files or folders")
    ap.add_argument("--model", default=None, help="path to grader.joblib")
    ap.add_argument("--save-overlay", help="folder to write annotated images to")
    a = ap.parse_args()

    bundle = load_model(a.model) if a.model else load_model()
    files = []
    for p in map(Path, a.paths):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXT) if p.is_dir() else [p]
    out = Path(a.save_overlay) if a.save_overlay else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    for f in files:
        try:
            r = grade_image(bundle, f)
        except ValueError as e:
            print(f"{f}: {e}")
            continue
        print(f"{f}: grade {r['grade']} ({r['label']})  confidence {r['confidence']:.0%}")
        if out:
            o = r["image"].copy()
            cv2.drawContours(o, [r["contour"]], -1, (0, 200, 0), 3)
            cv2.putText(o, f"{r['grade']} {r['confidence']:.0%}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
            cv2.imwrite(str(out / f"{f.stem}_graded.jpg"), o)


if __name__ == "__main__":
    main()
