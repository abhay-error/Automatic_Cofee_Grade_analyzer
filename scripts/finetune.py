"""Fine-tune an open-weight vision transformer on the bean crops.

    python scripts/finetune.py --model facebook/dinov2-base --crops crops --epochs 10

Uses the split written by make_crops.py. The best epoch is chosen on the validation split, and
the test split is scored once at the end.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

CLASSES = ["A", "B", "C", "D"]


def augment(img, rng):
    """Random rotation (beans have no 'up'), flips, mild zoom and brightness/contrast. No hue shift."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), rng.uniform(1.0, 1.25))
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128))
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1]
    img = img.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-12, 12)   # contrast, brightness
    return np.clip(img, 0, 255).astype(np.uint8)


class Crops(Dataset):
    def __init__(self, paths, root, mean, std, train):
        self.x = [cv2.cvtColor(cv2.imread(str(root / p)), cv2.COLOR_BGR2RGB) for p in paths]
        self.y = [CLASSES.index(p[0]) for p in paths]
        self.mean, self.std, self.train = np.array(mean, np.float32), np.array(std, np.float32), train
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = augment(self.x[i], self.rng) if self.train else self.x[i]
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), self.y[i]


def evaluate(model, loader, dev):
    model.eval()
    ys, ps = [], []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        for x, y in loader:
            ps += model(pixel_values=x.to(dev)).logits.argmax(-1).cpu().tolist()
            ys += y.tolist()
    return np.array(ys), np.array(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--crops", default="crops")
    ap.add_argument("--out", default="models/transformer")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5, help="backbone learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.crops)
    split = json.loads((root / "split.json").read_text())
    proc = AutoImageProcessor.from_pretrained(a.model)
    tr, va, te = (Crops(split[k], root, proc.image_mean, proc.image_std, k == "train") for k in ("train", "val", "test"))
    ld = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, num_workers=0, drop_last=sh)  # noqa: E731
    tl, vl, el = ld(tr, True), ld(va, False), ld(te, False)

    model = AutoModelForImageClassification.from_pretrained(
        a.model, num_labels=4, id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)},
        ignore_mismatched_sizes=True).to(dev)
    head = [p for n, p in model.named_parameters() if "classifier" in n]
    body = [p for n, p in model.named_parameters() if "classifier" not in n]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.head_lr}], weight_decay=0.05)
    total = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (0.1 * total)) * 0.5 * (1 + math.cos(math.pi * s / total)))
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    best, best_state, hist = -1, None, []
    for ep in range(a.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = lossf(model(pixel_values=x).logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        yv, pv = evaluate(model, vl, dev)
        acc = float((yv == pv).mean())
        hist.append({"epoch": ep + 1, "train_loss": run / len(tl), "val_acc": acc})
        print(f"epoch {ep + 1}/{a.epochs}  loss {run / len(tl):.3f}  val_acc {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    yt, pt = evaluate(model, el, dev)
    rep = classification_report(yt, pt, target_names=CLASSES, output_dict=True)
    print(classification_report(yt, pt, target_names=CLASSES))
    metrics = {"base_model": a.model, "best_val_accuracy": best, "test_accuracy": float((yt == pt).mean()),
               "test_macro_f1": float(f1_score(yt, pt, average="macro")), "n_train": len(tr), "n_val": len(va),
               "n_test": len(te), "epochs": a.epochs, "per_class": rep, "history": hist}
    print(f"TEST accuracy {metrics['test_accuracy']:.4f}  macro-F1 {metrics['test_macro_f1']:.4f}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(out, safe_serialization=True)        # fp16 halves the file size
    proc.save_pretrained(out)
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ConfusionMatrixDisplay.from_predictions(yt, pt, display_labels=CLASSES, cmap="Oranges", ax=ax[0], colorbar=False)
    ax[0].set_title(f"Test confusion matrix ({a.model.split('/')[-1]})")
    ax[1].plot([h["epoch"] for h in hist], [h["val_acc"] for h in hist], "o-", color="#8b5a2b", label="val accuracy")
    ax2 = ax[1].twinx()
    ax2.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], "s--", color="#999", label="train loss")
    ax[1].set(title="Fine-tuning curve", xlabel="Epoch", ylabel="Val accuracy")
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=140)
    print("Saved", out)


if __name__ == "__main__":
    main()
