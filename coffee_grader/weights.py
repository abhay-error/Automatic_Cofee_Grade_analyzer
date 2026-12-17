"""Download the fine-tuned transformer weights from the GitHub release if they are missing.

    python -m coffee_grader.weights
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/abhay-error/Automatic_Cofee_Grade_analyzer/releases/download/v1.0.0/transformer-weights.zip"
MODELS = Path(__file__).resolve().parent.parent / "models"


def ensure_weights(verbose: bool = True) -> bool:
    """True if models/transformer exists afterwards."""
    if (MODELS / "transformer" / "serving.json").exists():
        return True
    try:
        if verbose:
            print("Downloading fine-tuned transformer weights (one time)...", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(MODELS)
        return (MODELS / "transformer" / "serving.json").exists()
    except Exception as e:
        if verbose:
            print(f"Could not download weights: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    sys.exit(0 if ensure_weights() else 1)
