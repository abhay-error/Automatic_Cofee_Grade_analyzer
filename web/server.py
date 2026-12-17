"""Local web server for the coffee grade analyzer.

    python -m web.server            # http://127.0.0.1:8000
    python -m web.server --host 0.0.0.0 --port 8080   # expose on your network / in Docker

Everything runs on your machine; photos are never sent anywhere.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from coffee_grader import GRADES, __version__
from coffee_grader.features import extract_beans, load_image

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 20 * 1024 * 1024
MAX_FILES = 20
LOT_SCORE = {"A": 100, "B": 67, "C": 33, "D": 0}   # simple lot index; a convenience, not a standard

app = FastAPI(title="Coffee Grade Analyzer", version=__version__)
_state: dict = {"transformer": None, "classic": None, "tf_error": None}


def transformer():
    if _state["transformer"] is None and _state["tf_error"] is None:
        try:
            from coffee_grader.transformer import TransformerGrader
            _state["transformer"] = TransformerGrader()
        except Exception as e:  # missing weights or torch: fall back to the classical model
            _state["tf_error"] = str(e)
    return _state["transformer"]


def classic():
    if _state["classic"] is None:
        from coffee_grader.model import load_model
        _state["classic"] = load_model()
    return _state["classic"]


def _read(name: str):
    p = ROOT / "models" / name
    return json.loads(p.read_text()) if p.exists() else None


def grade_photo(img: np.ndarray, engine: str):
    beans = extract_beans(img)
    h, w = img.shape[:2]
    if not beans:
        return []
    crops = [c for _, c in beans]
    results = []
    if engine in ("best", "fast"):
        tf = transformer()
        if tf is None:
            raise HTTPException(503, f"Transformer model unavailable: {_state['tf_error']}")
        probs = tf.predict(crops, mode=engine)
        descr = [tf.describe(p) for p in probs]
    else:
        # The classical model was trained on one bean per photo, so it grades the largest bean only.
        from coffee_grader.features import extract_features
        bundle = classic()
        try:
            vec, _, _ = extract_features(img)
        except ValueError:
            return []
        p = bundle["model"].predict_proba(vec.reshape(1, -1))[0]
        i = int(np.argmax(p))
        g = bundle["classes"][i]
        descr = [{"grade": g, "label": GRADES[g], "confidence": float(p[i]),
                  "probabilities": {c: float(v) for c, v in zip(bundle["classes"], p)}}]
        beans = beans[:1]
    for (contour, _), d in zip(beans, descr):
        eps = 0.004 * cv2.arcLength(contour, True)
        poly = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        x, y, bw, bh = cv2.boundingRect(contour)
        results.append({**d, "polygon": [[round(px / w, 4), round(py / h, 4)] for px, py in poly],
                        "bbox": [round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)]})
    return results


@app.get("/api/health")
def health():
    tf = transformer()
    return {"status": "ok", "version": __version__, "transformer_loaded": tf is not None,
            "device": tf.device if tf else "cpu", "transformer_error": _state["tf_error"]}


@app.get("/api/model")
def model_info():
    tf = transformer()
    return {"transformer": _read("transformer_metrics.json"), "classic": _read("metrics.json"),
            "benchmark": _read("backbone_benchmark.json"), "grades": GRADES,
            "engines": (["best", "fast"] if tf else []) + ["classic"],
            "serving": tf.cfg if tf else None}


@app.post("/api/grade")
async def grade(files: list[UploadFile] = File(...), engine: str = Form("fast")):
    engine = {"transformer": "fast"}.get(engine, engine)   # older clients
    if engine not in ("best", "fast", "classic"):
        raise HTTPException(400, "engine must be 'best', 'fast' or 'classic'")
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"At most {MAX_FILES} photos per request.")
    out, t0 = [], time.time()
    for f in files:
        data = await f.read()
        entry = {"filename": f.filename, "beans": [], "error": None}
        if len(data) > MAX_BYTES:
            entry["error"] = "File larger than 20 MB."
        else:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                entry["error"] = "Not a readable image."
            else:
                img = load_image(img)
                entry["width"], entry["height"] = img.shape[1], img.shape[0]
                entry["beans"] = grade_photo(img, engine)
                if not entry["beans"]:
                    entry["error"] = "No bean found. Use a plain light background."
        out.append(entry)
    counts = {g: 0 for g in GRADES}
    for e in out:
        for b in e["beans"]:
            counts[b["grade"]] += 1
    n = sum(counts.values())
    summary = {"beans": n, "counts": counts,
               "percent": {g: (100 * c / n if n else 0) for g, c in counts.items()},
               "lot_index": (sum(LOT_SCORE[g] * c for g, c in counts.items()) / n) if n else None,
               "defect_rate": (100 * counts["D"] / n) if n else None}
    return JSONResponse({"engine": engine, "seconds": round(time.time() - t0, 2), "photos": out, "summary": summary})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/samples", StaticFiles(directory=Path(__file__).resolve().parent / "samples"), name="samples")
_assets = ROOT / "assets"
if _assets.exists():
    app.mount("/assets", StaticFiles(directory=_assets), name="assets")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    import os
    cloud = "PORT" in os.environ                      # Render, Railway, Cloud Run, Spaces... set PORT
    ap.add_argument("--host", default="0.0.0.0" if cloud else "127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.no_browser and not cloud:
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}")).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
