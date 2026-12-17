"""Linear-probe benchmark: which open-weight transformer separates the four grades best?

Each backbone is frozen, embeds the bean crops, and a logistic regression is fit on the train
split and scored on the validation split. The test split is NOT touched here.

    python scripts/benchmark_backbones.py --crops crops
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

CANDIDATES = [
    "facebook/dinov2-small",
    "facebook/dinov2-base",
    "google/vit-base-patch16-224-in21k",
    "microsoft/swin-base-patch4-window7-224",
    "microsoft/beit-base-patch16-224-pt22k-ft22k",
]


def load(paths, root):
    return [cv2.cvtColor(cv2.imread(str(root / p)), cv2.COLOR_BGR2RGB) for p in paths]


@torch.no_grad()
def embed(name, images, dev, bs=64):
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(dev).eval().half()
    out = []
    for i in range(0, len(images), bs):
        x = proc(images=images[i:i + bs], return_tensors="pt")["pixel_values"].to(dev).half()
        o = model(pixel_values=x)
        h = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
        if name.startswith("facebook/dinov2"):   # CLS + mean patch token, the recommended DINOv2 probe
            h = torch.cat([o.last_hidden_state[:, 0], o.last_hidden_state[:, 1:].mean(1)], -1)
        out.append(h.float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="crops")
    ap.add_argument("--out", default="models/backbone_benchmark.json")
    a = ap.parse_args()
    root = Path(a.crops)
    split = json.loads((root / "split.json").read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load(split["train"], root), load(split["val"], root)
    ytr = [p[0] for p in split["train"]]
    yva = [p[0] for p in split["val"]]
    rows = []
    for name in CANDIDATES:
        t = time.time()
        try:
            Xtr, Xva = embed(name, tr, dev), embed(name, va, dev)
        except Exception as e:
            print(f"{name}: skipped ({e})")
            continue
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(Xtr), ytr)
        p = clf.predict(sc.transform(Xva))
        r = {"model": name, "val_accuracy": float(accuracy_score(yva, p)),
             "val_macro_f1": float(f1_score(yva, p, average="macro")), "seconds": round(time.time() - t)}
        rows.append(r)
        print(r)
    rows.sort(key=lambda r: -r["val_accuracy"])
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print("\nBest:", rows[0]["model"])


if __name__ == "__main__":
    main()
