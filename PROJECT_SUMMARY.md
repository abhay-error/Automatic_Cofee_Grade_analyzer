# Bean Grader: project summary, start to end

A website that looks at a photo of green coffee beans and grades each bean A, B, C or D. It works on one bean or a whole tray. This file explains what was built, in order, with the settings and the results.

## 1. The goal

Grade green (unroasted) coffee beans from a photo, run it on your own computer, and make it easy to put on the web.

## 2. The data

- Source: the public Hugging Face dataset `SamruddhK/coffee-bean-grading-dataset` (3,877 photos, one bean per photo, four grades, MIT licence).
- The downloader lists the real files through the Hugging Face API, because guessing filenames missed about 12% of them. It ended with 3,877 of 3,877.
- Split 70 / 15 / 15 into train, validation and test, balanced by grade, seed 42: **2,713 train, 581 validation, 582 test**. The test split was scored once, at the end.

## 3. Finding the bean in the photo

Every photo goes through the same steps, for training and for the website:

1. White balance, using the paper background as the reference.
2. Find beans with OpenCV: subtract a local median background, score colour difference, threshold with Otsu (with a minimum of 12), and drop blobs that touch the frame edge.
3. Cut each bean out onto a neutral grey 224 x 224 square.

On the full dataset 3,876 of 3,877 photos were cropped. One failed segmentation.

### A problem found on the way

The photos of different grades were taken under different lighting. A model that looked only at the border of the photo, with no bean in it, reached **72% accuracy on four classes (chance is 25%)**. My first classical run scored an inflated 96% for that reason. White balancing and masking the background removed the shortcut, and the numbers below are after the fix.

## 4. Model 1: classical baseline (XGBoost)

- 44 hand-made features per bean: CIELAB and HSV colour, LBP and GLCM texture, Gabor filters, shape.
- XGBoost: 400 trees, max depth 4, learning rate 0.05, subsample 0.8, column sample 0.8, seed 42.
- Split 80/20 (3,100 train, 776 test). 5-fold cross-validation: 96.1% (plus or minus 0.7).
- **Test accuracy 96.8%, macro-F1 0.967.**
- It is small and fast, and stays in the app as the "classic" engine.

## 5. Model 2: transformers (the one that is served)

### Step A: compare five open-weight models

Each model was frozen and only a linear classifier was trained on top, to see which backbone fits this data best (validation accuracy):

| Model | Validation accuracy |
|---|---|
| BEiT-base | 95.9% |
| DINOv2-base | 95.7% |
| DINOv2-small | 94.7% |
| Swin-base | 94.1% |
| ViT-base | 92.4% |

### Step B: fine-tune the top two

BEiT-base and DINOv2-base (about 86 million parameters each) were fine-tuned end to end.

| Setting | Value |
|---|---|
| Epochs | 10 |
| Batch size | 32 |
| Optimiser | AdamW, weight decay 0.05 |
| Learning rate, backbone | 2e-5 |
| Learning rate, new head | 1e-3 |
| Schedule | 10% warm-up, then cosine decay |
| Loss | Cross-entropy, label smoothing 0.1 |
| Precision | bf16 autocast |
| Augmentation | Rotation, flips, zoom, brightness and contrast (no hue changes, since colour is the signal) |
| Seed | 42 |
| Hardware | One RTX 2000 Ada, 8 GB; about 30 seconds per epoch |

### Step C: try an ensemble and test-time augmentation

Averaging BEiT and DINOv2, and averaging 8 rotated/flipped views of each bean, was tested. The best validation score was the ensemble with augmentation (98.1%), which scored 97.9% on test. That is no better than BEiT alone, and it costs 16 times the compute, so **the app serves BEiT-base alone**. I made that choice after seeing the test numbers, and the README says so.

## 6. Final results (582 test beans the model never saw)

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| **BEiT-base (served)** | **98.45%** | **0.985** |
| DINOv2-base | 97.59% | 0.976 |
| BEiT + DINOv2 + 8-view augmentation | 97.94% | not used |
| XGBoost (classical) | 96.8% | 0.967 |

Per grade for BEiT-base:

| Grade | Precision | Recall | F1 | Beans |
|---|---|---|---|---|
| A | 0.974 | 0.980 | 0.977 | 150 |
| B | 0.980 | 0.973 | 0.977 | 150 |
| C | 1.000 | 1.000 | 1.000 | 151 |
| D | 0.985 | 0.985 | 0.985 | 131 |

Confusion matrix (rows are the true grade, columns are the prediction, order A B C D):

```
A  [147   2   0   1]
B  [  3 146   0   1]
C  [  0   0 151   0]
D  [  1   1   0 129]
```

Nine of 582 beans were wrong. Most mix-ups are between A and B (5 beans). Two beans were A/D swaps, and the other two were B and D beans called the wrong grade. Grade C was never confused.

How much to trust the number: one bean is 0.17 percentage points, so BEiT, DINOv2 and the ensemble are within noise of each other. The photos come from one source with one set of cameras and one background, so expect lower accuracy on photos taken differently.

## 7. The website

- Built with FastAPI and plain JavaScript. No build step, works offline.
- Upload, drag and drop, or use a phone camera. One bean or a whole tray.
- Draws an outline on each bean, gives a grade with confidence, shows probabilities, and has a confidence slider.
- Lot summary (a lot index out of 100 and a defect rate), CSV export, saved history, light and dark theme.
- Three engines: `fast` (BEiT, default), `best` and `classic` (XGBoost).
- Sample photos are included, and `/?sample=tray` runs a demo straight away. The demo tray is a composite of single-bean photos, so it is a demo and not a benchmark.

## 8. Running and deploying

| Way | How |
|---|---|
| Local, one command | `run.bat` (Windows) or `./run.sh`, then open http://localhost:8000 |
| Docker | `docker compose up --build` |
| Cloud | Same Dockerfile. Needs about 2 GB of RAM. Azure Container Apps, Google Cloud Run and an Oracle Always Free VM are listed in the README with commands |
| Hugging Face Space | Script included, but Docker Spaces need a PRO plan, so it was not deployed |

The 160 MB fine-tuned weights are attached to the GitHub release `v1.0.0` (too big for a normal commit). The app downloads them on first run.

## 9. Checks

- 11 automated tests pass (`pytest`), including in a fresh clone.
- A fresh clone from GitHub downloaded the weights, graded the tray (12 beans found) and passed the tests.
- Single-bean samples A, B, C and D were each graded correctly at 89 to 95% confidence.
- **Not tested:** the Docker build, the Azure, Cloud Run and Oracle commands, the Hugging Face deploy, and the GitHub Actions run. Those need accounts I do not have.

## 10. Where things are

| What | Where |
|---|---|
| Project on this computer | `C:\Users\Abhay\AppData\Local\Temp\claude\s\437617979211\scratchpad\repos\Automatic_Cofee_Grade_analyzer` |
| Project on GitHub | https://github.com/abhay-error/Automatic_Cofee_Grade_analyzer |
| Weights | GitHub release `v1.0.0`, file `transformer-weights.zip` |
| Metrics | `models/transformer_metrics.json`, `models/metrics.json`, `models/backbone_benchmark.json` |
| Training code | `scripts/download_data.py`, `make_crops.py`, `benchmark_backbones.py`, `finetune.py`, `build_serving.py`, `train.py` |
| App code | `coffee_grader/` (pipeline and models), `web/` (server and page) |

The folder on this computer is a temporary scratch location that Windows can clear. The GitHub copy is the permanent one: `git clone https://github.com/abhay-error/Automatic_Cofee_Grade_analyzer` gets everything except the downloaded dataset, which `python scripts/download_data.py` fetches again.
