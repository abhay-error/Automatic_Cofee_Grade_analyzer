"""Inference with the fine-tuned vision transformer(s), in Hugging Face format.

models/transformer/serving.json says which models to load and whether to use test-time
augmentation (TTA). Two modes: "best" (the configuration that won on validation, usually an
ensemble with TTA) and "fast" (the best single model, one forward pass per bean).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from . import GRADES

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "transformer"


def _dihedral(x: np.ndarray) -> list[np.ndarray]:
    out = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))      # x is (n, H, W, 3)
        out += [r, r[:, :, ::-1]]
    return out


class TransformerGrader:
    def __init__(self, model_dir=DEFAULT_DIR, device: str | None = None):
        model_dir = Path(model_dir)
        if model_dir == DEFAULT_DIR:
            from .weights import ensure_weights
            ensure_weights()
        cfg_path = model_dir / "serving.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"No fine-tuned transformer in {model_dir}. See the README, or run scripts/build_serving.py.")
        self.cfg = json.loads(cfg_path.read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32   # fp16 is slow on most CPUs
        self.classes = self.cfg["classes"]
        self.models: dict[str, tuple] = {}
        for name in sorted({n for mode in ("best", "fast") for n in self.cfg[mode]["models"]}):
            d = model_dir / name
            m = AutoModelForImageClassification.from_pretrained(d, torch_dtype=self.dtype).to(self.device).eval()
            p = AutoImageProcessor.from_pretrained(d)
            self.models[name] = (m, np.array(p.image_mean, np.float32), np.array(p.image_std, np.float32))
        self.name = "+".join(self.cfg["best"]["models"])

    @torch.no_grad()
    def _run(self, name: str, crops_rgb: np.ndarray, batch: int = 32) -> np.ndarray:
        m, mean, std = self.models[name]
        out = []
        for i in range(0, len(crops_rgb), batch):
            x = ((crops_rgb[i:i + batch].astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2)
            lg = m(pixel_values=torch.from_numpy(np.ascontiguousarray(x)).to(self.device, self.dtype)).logits.float()
            out.append(torch.softmax(lg, -1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, crops_bgr: list[np.ndarray], mode: str = "best") -> np.ndarray:
        """Class probabilities, shape (n, 4), for 224x224 bean crops from coffee_grader.features.extract_beans."""
        if not crops_bgr:
            return np.zeros((0, len(self.classes)), np.float32)
        conf = self.cfg["best" if mode == "best" else "fast"]
        rgb = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr])
        views = _dihedral(rgb) if conf["tta"] else [rgb]
        total = sum(self._run(n, v) for n in conf["models"] for v in views)
        return total / (len(conf["models"]) * len(views))

    def describe(self, p: np.ndarray) -> dict:
        i = int(np.argmax(p))
        g = self.classes[i]
        return {"grade": g, "label": GRADES[g], "confidence": float(p[i]),
                "probabilities": {c: float(v) for c, v in zip(self.classes, p)}}
