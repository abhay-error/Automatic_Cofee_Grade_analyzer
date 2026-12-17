"""Compare single models, test-time augmentation (TTA) and an ensemble; install the best to serve.

Every configuration is scored on the validation split and the winner is chosen from that alone.
The test split is only reported. Ties go to the cheaper configuration.

    python scripts/build_serving.py --crops crops
"""
import argparse
import itertools
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoImageProcessor, AutoModelForImageClassification

CLASSES = ["A", "B", "C", "D"]


def dihedral(img):
    """The 8 rotations/flips of a square image. Beans have no 'up', and training used the same moves."""
    out = []
    for k in range(4):
        r = np.rot90(img, k)
        out += [r, r[:, ::-1]]
    return out


@torch.no_grad()
def probs(model_dir, imgs_rgb, tta, dev, bs=48):
    proc = AutoImageProcessor.from_pretrained(model_dir)
    mean, std = np.array(proc.image_mean, np.float32), np.array(proc.image_std, np.float32)
    model = AutoModelForImageClassification.from_pretrained(model_dir, torch_dtype=torch.float16).to(dev).eval()
    views = 8 if tta else 1
    res = np.zeros((len(imgs_rgb), 4), np.float32)
    for v in range(views):
        batch_in = [(dihedral(i)[v] if tta else i) for i in imgs_rgb]
        for s in range(0, len(batch_in), bs):
            x = np.stack([(b.astype(np.float32) / 255 - mean) / std for b in batch_in[s:s + bs]]).transpose(0, 3, 1, 2)
            lg = model(pixel_values=torch.from_numpy(np.ascontiguousarray(x)).to(dev).half()).logits.float()
            res[s:s + bs] += torch.softmax(lg, -1).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return res / views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="crops")
    ap.add_argument("--cand", default="models/candidates")
    ap.add_argument("--out", default="models/transformer")
    ap.add_argument("--serve", help="comma-separated model names to serve (single pass, no TTA), overriding the validation winner. Use when a cheaper model is statistically tied.")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.crops)
    split = json.loads((root / "split.json").read_text())
    load = lambda ps: [cv2.cvtColor(cv2.imread(str(root / p)), cv2.COLOR_BGR2RGB) for p in ps]  # noqa: E731
    imgs = {k: load(split[k]) for k in ("val", "test")}
    y = {k: np.array([CLASSES.index(p[0]) for p in split[k]]) for k in ("val", "test")}
    cands = sorted(d for d in Path(a.cand).iterdir() if (d / "config.json").exists())
    P = {(d.name, t, k): probs(d, imgs[k], t, dev) for d in cands for t in (False, True) for k in ("val", "test")}

    rows = []
    names = [d.name for d in cands]
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            for t in (False, True):
                pv = sum(P[(n, t, "val")] for n in combo) / len(combo)
                pt = sum(P[(n, t, "test")] for n in combo) / len(combo)
                rows.append({"models": list(combo), "tta": t, "val_accuracy": float((pv.argmax(1) == y["val"]).mean()),
                             "test_accuracy": float((pt.argmax(1) == y["test"]).mean()),
                             "test_macro_f1": float(f1_score(y["test"], pt.argmax(1), average="macro")),
                             "cost": len(combo) * (8 if t else 1), "_pt": pt})
    rows.sort(key=lambda r: (-round(r["val_accuracy"], 4), r["cost"]))
    for r in rows:
        print(f"{'+'.join(r['models']):24s} tta={str(r['tta']):5s} val {r['val_accuracy']:.4f}  test {r['test_accuracy']:.4f}  cost x{r['cost']}")
    best = rows[0]
    if a.serve:
        want = sorted(a.serve.split(","))
        best = next(r for r in rows if sorted(r["models"]) == want and not r["tta"])
        print(f"Serving override: {want} (single pass); validation winner was {'+'.join(rows[0]['models'])}")
    fastest = min((r for r in rows if len(r["models"]) == 1 and not r["tta"]), key=lambda r: -r["val_accuracy"])

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    keep = sorted(set(best["models"]) | set(fastest["models"]))
    for n in keep:
        shutil.copytree(Path(a.cand) / n, out / n, ignore=shutil.ignore_patterns("train_metrics.json", "evaluation.png"))
    cfg = {"best": {"models": best["models"], "tta": best["tta"]}, "fast": {"models": fastest["models"], "tta": False}, "classes": CLASSES}
    (out / "serving.json").write_text(json.dumps(cfg, indent=2))

    pt = best["_pt"].argmax(1)
    report = {"selected": cfg, "n_val": int(len(y["val"])), "n_test": int(len(y["test"])),
              "test_accuracy": best["test_accuracy"], "test_macro_f1": best["test_macro_f1"],
              "fast_test_accuracy": fastest["test_accuracy"],
              "per_class": classification_report(y["test"], pt, target_names=CLASSES, output_dict=True),
              "confusion_matrix": confusion_matrix(y["test"], pt).tolist(),
              "all_configs": [{k: v for k, v in r.items() if k != "_pt"} for r in rows],
              "candidates": {d.name: json.loads((d / "train_metrics.json").read_text())["base_model"] for d in cands}}
    Path("models/transformer_metrics.json").write_text(json.dumps(report, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ConfusionMatrixDisplay.from_predictions(y["test"], pt, display_labels=CLASSES, cmap="Oranges", ax=ax[0], colorbar=False)
    ax[0].set_title(f"Test confusion matrix ({'+'.join(best['models'])}{', TTA' if best['tta'] else ''})")
    top = rows[:8][::-1]
    ax[1].barh([f"{'+'.join(r['models'])}{' +TTA' if r['tta'] else ''}" for r in top], [100 * r["val_accuracy"] for r in top], color="#8b5a2b")
    ax[1].set(title="Validation accuracy by configuration", xlabel="%", xlim=(90, 100))
    fig.tight_layout()
    Path("assets").mkdir(exist_ok=True)
    fig.savefig("assets/transformer_evaluation.png", dpi=140)
    print(f"\nServing: {cfg['best']}  | fast mode: {cfg['fast']}")
    print(f"TEST accuracy {best['test_accuracy']:.4f} (macro-F1 {best['test_macro_f1']:.4f}); fast mode {fastest['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
