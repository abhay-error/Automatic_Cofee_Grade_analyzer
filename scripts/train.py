"""Extract features from data/<grade>/*.jpg, train XGBoost, report held-out metrics, save the model.

    python scripts/train.py --data data
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffee_grader.features import extract_features, feature_names, load_image  # noqa: E402


def featurize(path):
    try:
        return extract_features(load_image(path))[0]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    files, labels = [], []
    for g in sorted(p.name for p in Path(a.data).iterdir() if p.is_dir()):
        for f in sorted(p for p in (Path(a.data) / g).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            files.append(f), labels.append(g)
    print(f"{len(files)} images found")
    feats = Parallel(n_jobs=-1)(delayed(featurize)(f) for f in files)
    keep = [i for i, v in enumerate(feats) if v is not None]
    dropped = len(files) - len(keep)
    X = np.stack([feats[i] for i in keep])
    y_raw = np.array([labels[i] for i in keep])
    print(f"{len(keep)} usable ({dropped} dropped: no bean segmented)")

    classes = sorted(set(y_raw))
    y = np.array([classes.index(v) for v in y_raw])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=a.seed)

    def make():
        return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="mlogloss", random_state=a.seed, n_jobs=-1)

    cv = cross_val_score(make(), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=a.seed), scoring="accuracy")
    clf = make().fit(Xtr, ytr)
    pred = clf.predict(Xte)
    metrics = {
        "n_images": len(files), "n_usable": len(keep), "n_train": len(ytr), "n_test": len(yte),
        "cv_accuracy_mean": float(cv.mean()), "cv_accuracy_std": float(cv.std()),
        "test_accuracy": float(accuracy_score(yte, pred)),
        "test_macro_f1": float(f1_score(yte, pred, average="macro")),
        "per_class": classification_report(yte, pred, target_names=classes, output_dict=True),
    }
    print(classification_report(yte, pred, target_names=classes))
    print(f"5-fold CV accuracy (train split): {cv.mean():.3f} +/- {cv.std():.3f}")
    print(f"Held-out test accuracy: {metrics['test_accuracy']:.3f}   macro-F1: {metrics['test_macro_f1']:.3f}")

    out = Path(a.out); out.mkdir(exist_ok=True)
    final = make().fit(X, y)   # refit on everything for deployment; the numbers above stay held-out
    joblib.dump({"model": final, "classes": classes, "features": feature_names()}, out / "grader.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    Path("assets").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=classes, cmap="Oranges", ax=ax[0], colorbar=False)
    ax[0].set_title("Confusion matrix (held-out test set)")
    imp = clf.feature_importances_
    top = np.argsort(imp)[-12:]
    ax[1].barh(np.array(feature_names())[top], imp[top], color="#8b5a2b")
    ax[1].set_title("Top 12 features by importance")
    fig.tight_layout(); fig.savefig("assets/evaluation.png", dpi=140)
    print("Saved models/grader.joblib, models/metrics.json, assets/evaluation.png")


if __name__ == "__main__":
    main()
