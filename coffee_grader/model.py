from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from . import GRADES
from .features import extract_features, load_image

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "grader.joblib"


def load_model(path=DEFAULT_MODEL):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run: python scripts/download_data.py && python scripts/train.py")
    return joblib.load(path)


def grade_image(model_bundle, image):
    """Grade one bean image (path or BGR array). Returns dict with grade, label, probabilities."""
    img = load_image(image)
    vec, mask, contour = extract_features(img)
    clf, classes = model_bundle["model"], model_bundle["classes"]
    proba = clf.predict_proba(vec.reshape(1, -1))[0]
    best = int(np.argmax(proba))
    return {
        "grade": classes[best],
        "label": GRADES[classes[best]],
        "confidence": float(proba[best]),
        "probabilities": {c: float(p) for c, p in zip(classes, proba)},
        "image": img, "mask": mask, "contour": contour,
    }
