# Bean Grader: coffee bean grading from a photo

Take a photo of green (pre-roast) coffee beans and get each bean graded A (premium), B (good), C (standard) or D (defective), with a confidence for every bean and a summary for the whole lot. It runs on your own machine, in a browser, with no account and no upload.

A fine-tuned BEiT vision transformer scores **98.5%** on 582 held-out beans. The website handles one bean or a whole tray in a single photo.

![The website grading a tray of 12 beans](assets/website_tray.png)

## Run it

The quickest way, on Windows, macOS or Linux. This creates a virtualenv, installs everything, downloads the model weights (about 160 MB, once) and opens the site:

```bash
git clone https://github.com/abhay-error/Automatic_Cofee_Grade_analyzer.git
cd Automatic_Cofee_Grade_analyzer
run.bat          # Windows
./run.sh         # macOS / Linux
```

With Docker:

```bash
docker compose up --build        # then open http://localhost:8000
```

### Put it on the web

The same `Dockerfile` runs anywhere. It reads the `PORT` environment variable and needs about 2 GB of RAM, so most free tiers (Render's 512 MB, Koyeb's) are too small.

| Host | Cost | Notes |
|---|---|---|
| Azure Container Apps | Free for students ([Azure for Students](https://azure.microsoft.com/free/students), also in the GitHub Student Pack) | Commands below |
| Google Cloud Run | Monthly free allowance, card required | `gcloud run deploy --source . --memory 2Gi --port 8000` |
| Oracle Always Free VM | Free, card for identity check | `docker compose up --build -d` on the VM |
| Hugging Face Space | Docker Spaces need PRO | `python deploy/huggingface_space.py --name coffee-bean-grader` |
| Render | Paid 2 GB plan | `render.yaml` is included |

Azure Container Apps, from the repo root with the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) installed:

```bash
az login
az group create -n coffee-grader -l westeurope
az containerapp up -n coffee-grader -g coffee-grader --source . --ingress external --target-port 8000
az containerapp update -n coffee-grader -g coffee-grader --cpu 1 --memory 2Gi
```

The last command prints nothing useful on its own; the site address is in the output of `az containerapp show -n coffee-grader -g coffee-grader --query properties.configuration.ingress.fqdn`. These cloud commands are written from the vendors' docs and I have not run them on a live account, so open an issue if one needs fixing.

Try it without photos: open the site and click a sample, or go to `http://localhost:8000/?sample=tray`.

## Using it

- Photograph beans on a plain, light surface (white paper is ideal) with even light.
- Space the beans apart. Touching beans are read as one blob.
- Any number of beans per photo, up to 20 photos at a time. Drag and drop, pick files, or use the phone camera.
- Click a bean or its chip to see the probability for each grade. Beans below your confidence threshold are dashed so you can recheck them.
- Export the results as CSV. Past lots are kept in your browser only.

There is also a command line:

```bash
python predict.py bean.jpg
python predict.py photos/ --save-overlay out/
```

## How accurate is it

The data is the public [coffee bean grading dataset](https://huggingface.co/datasets/SamruddhK/coffee-bean-grading-dataset) (3,877 photos, one bean each, four grades; MIT). Split 70/15/15 into train, validation and test, stratified by grade. The test split was scored once at the end.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| **BEiT-base, fine-tuned (served)** | **98.5%** | 0.985 |
| DINOv2-base, fine-tuned | 97.6% | 0.976 |
| BEiT + DINOv2 ensemble, 8-view test-time augmentation | 97.9% | 0.979 |
| Classical: 44 hand-made features + XGBoost | 96.8% | 0.967 |

BEiT per grade: A 0.977 F1, B 0.977, C 1.000, D 0.985. Of 582 test beans, 9 were wrong, mostly A and B mixed up.

Things worth knowing about these numbers:

- **The ensemble did not help.** Validation picked it by one image out of 581, and on the test set it was slightly worse than BEiT alone while costing 16 times the compute. I serve single BEiT. I made that choice after seeing the test numbers, so treat the 98.5% as slightly optimistic and the gaps between the top three rows as noise (582 beans means one bean is 0.17%).
- **The classical row used a different split** (80/20, 776 test images), so it is a rough comparison.
- **Five transformers were compared before fine-tuning**, frozen with a linear classifier on validation: BEiT-base 95.9%, DINOv2-base 95.7%, DINOv2-small 94.7%, Swin-base 94.1%, ViT-base 92.4%. The top two were then fine-tuned. Full tables are in `models/`.

### A shortcut in the dataset

Each grade was photographed in slightly different lighting. A model that never sees a bean, only the border of the photo, still gets 72% on the four grades (chance is 25%). So a model can look good by recognising the lighting. To avoid that, every bean is cut out, white-balanced against its own paper, and pasted on a neutral grey square before any model sees it. Some crops still keep a faint shadow, and bean size still correlates a little with camera distance. Expect lower accuracy on photos from a setup the dataset doesn't cover.

## How it works

1. **Find the beans.** Estimate the local paper colour, score each pixel by its distance from it (colour weighted over brightness so shadows drop out), threshold, and keep the blobs that look like beans.
2. **Normalise.** White-balance against the paper, crop each bean, mask the background to grey, resize to 224 x 224. Training and the website use the same function, so they see identical input.
3. **Classify.** The fine-tuned BEiT gives a probability for each grade.
4. **Summarise.** Counts per grade, the share of defective beans, and a simple lot index (A = 100, B = 67, C = 33, D = 0). The index is a convenience I made up, not an industry standard.

Project layout:

```
coffee_grader/   segmentation, features, model code
web/             FastAPI server and the single-page site (no build step, no CDN)
scripts/         download data, make crops, benchmark, fine-tune, build serving config
models/          metrics, classical model; transformer weights come from the GitHub release
tests/           pytest suite, run in CI
```

## Retrain it

```bash
pip install -r requirements-train.txt
python scripts/download_data.py --per-class 1100 --out data      # all 3,877 photos
python scripts/make_crops.py --data data --out crops
python scripts/benchmark_backbones.py --crops crops              # optional: compare backbones
python scripts/finetune.py --model microsoft/beit-base-patch16-224-pt22k-ft22k --out models/candidates/beit-base
python scripts/build_serving.py --crops crops --serve beit-base
```

Fine-tuning took about 30 seconds per epoch (10 epochs) on an 8 GB RTX 2000 Ada laptop GPU. All models used here are Apache-2.0 open weights.

## Limits

- Trained on Arabica from Coorg, India, photographed on paper. Other origins, backgrounds and cameras are untested.
- The labels are expert judgements of how a bean looks, not a cup-quality score. This is not a certified grading.
- The classical model and CLI grade one bean per photo; the website's transformer handles many.
- The "mixed tray" sample is a composite I built from test-set beans for the demo, with every bean resized to the same size. It is not a real tray photo and not a benchmark.

## Cite

If this helps your work, please cite the dataset and the papers listed in [publications](https://github.com/abhay-error/publications). Code is MIT; see `LICENSE`.
