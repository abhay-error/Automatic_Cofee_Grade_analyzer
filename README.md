# Automatic coffee grade analyzer

Grades a photo of a single green (pre-roast) Arabica coffee bean as A (premium), B (good), C (standard) or D (defective). It cuts the bean out of the photo, measures 44 colour, texture and shape features, and classifies them with XGBoost. Everything runs on a laptop CPU, no GPU needed.

This is the practical side of my coffee grading papers (see [publications](https://github.com/abhay-error/publications)). It uses the same classical feature families as that work: CIELAB colour, LBP, GLCM, Gabor and morphology. It does not include the YOLOv11 or CGO-XGBoost parts of those papers.

![Evaluation](assets/evaluation.png)

## Results

Trained on 800 images, 200 per grade, sampled at random from the [coffee bean grading dataset](https://huggingface.co/datasets/SamruddhK/coffee-bean-grading-dataset) on Hugging Face. The 160 images in the test set were never used for training.

| Grade | Precision | Recall | F1 |
|---|---|---|---|
| A, premium | 0.87 | 0.85 | 0.86 |
| B, good | 0.80 | 0.90 | 0.85 |
| C, standard | 1.00 | 0.93 | 0.96 |
| D, defective | 0.90 | 0.88 | 0.89 |

Test accuracy is 88.7% (macro-F1 0.889). Five-fold cross-validation on the training split gives 93.0% +/- 1.8%; the 160-image test set is small, so I quote the lower number. Most errors are A mistaken for B. Raw numbers are in [`models/metrics.json`](models/metrics.json).

### A caveat about the dataset

The grades in this dataset were photographed under slightly different lighting and on different paper. A model that never sees the bean, only the image border and aspect ratio, scores 72% on the four grades (chance is 25%). My first version scored 96% partly for that reason. I now white-balance every photo against its own paper background before measuring colour, which brought accuracy down to the figure above. Bean size and shape can still correlate with camera distance, so expect lower accuracy on photos taken in a setup the dataset doesn't cover.

## Run it

```bash
git clone https://github.com/abhay-error/Automatic_Cofee_Grade_analyzer.git
cd Automatic_Cofee_Grade_analyzer
pip install -r requirements.txt
```

The trained model is already in `models/`. To grade photos:

```bash
python predict.py bean.jpg                    # one image
python predict.py photos/ --save-overlay out/ # a folder, with annotated copies
streamlit run app.py                          # upload page in the browser
```

Photograph one bean on a plain light background with even light. Several beans in one frame won't work; the segmenter picks one blob.

## Retrain

```bash
python scripts/download_data.py --per-class 200 --out data   # about 800 images, ~50 MB after resizing
python scripts/train.py --data data
```

Use `--per-class 800` to train on most of the dataset. You can also point `train.py --data` at your own folder with one subfolder per grade.

## How it works

1. **Segment.** Estimate the local paper colour with a coarse median filter, score each pixel by its CIELAB distance from it (chroma weighted over lightness so the shadow drops out), threshold, and keep the largest blob that doesn't touch the frame edge.
2. **White-balance** the image against the paper.
3. **Measure 44 features** on the bean: 11 colour (L\*a\*b\*, HSV, lightness percentiles), 10 LBP bins, 6 GLCM statistics, 8 Gabor responses, 9 shape descriptors (area, aspect ratio, solidity, circularity, Hu moments).
4. **Classify** with XGBoost. Colour, size and solidity matter most (see the chart above).

Code is in [`coffee_grader/features.py`](coffee_grader/features.py).

## Limitations

- One bean per photo.
- Trained on Coorg Arabica photographed on paper. Other origins, backgrounds or phones are untested.
- The labels are expert grades of the visible bean, not a cup-quality score.

## Citation

If you use this, please cite the dataset and papers listed in [publications](https://github.com/abhay-error/publications).
