# Wildfire Smoke and Fire Detection: YOLOv8n vs YOLO26n

[![tests](https://github.com/MayThetKhine/wildfire-smoke-and-fire-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/MayThetKhine/wildfire-smoke-and-fire-detection/actions/workflows/tests.yml)

**Why I built this.** I'm from Myanmar, where we rarely heard about wildfires. I moved to Canada in January 2026, and in my first summer in the Okanagan Valley I received my first wildfire alert. That summer, the [Bradley Creek fire](https://www.cp24.com/news/canada/2026/08/05/it-looked-like-a-war-zone-okanagan-chief-describes-devastation-after-bc-wildfire/) near Vernon destroyed about 230 homes, and the [Bald Range fire](https://en.wikipedia.org/wiki/Bald_Range_fire) burned 5,000 hectares within three hours of being noticed. British Columbia is [expanding its smoke-detection camera network](https://news.gov.bc.ca/releases/2025FOR0024-000562), but no one can watch every camera, every minute. I wanted to know if a small AI model could take that first look.

**What this project does.** It trains and fairly compares two nano-size YOLO models on the D-Fire dataset (21,527 images), and tests them as a smoke and fire alarm: overall, in low light, and with proper statistics.

*Self-defined project for ENGR 501: Deep and Reinforcement Learning for Engineers, The University of British Columbia, by May Thet Khine.*

[Technical report (PDF)](report/Wildfire_Technical_Report_May_Thet_Khine.pdf) · [Comparison notebook](notebooks/03_yolo26_comparison.ipynb)

## Key results

Test set: 4,306 images never seen in training. Alarm = "at least one smoke or fire box with confidence ≥ 0.25". Ranges are 95% Wilson confidence intervals.

| | YOLOv8n | YOLO26n |
| --- | --- | --- |
| mAP@0.5 / mAP@0.5:0.95 | 0.752 / 0.431 | **0.767 / 0.442** |
| Smoke / fire mAP@0.5 | 0.815 / 0.690 | **0.826 / 0.708** |
| Smoke or fire images caught | 95.7% (94.8–96.5) | 96.2% (95.4–96.9) |
| **False alarms** (of 2,005 background images) | 2.8% (56 images) | **1.7% (35 images)** |
| Night subset (788 images): caught | 99.3% | 99.5% |
| **Night subset: false alarms** (of 229) | 3.9% (9) | **0.9% (2)** |
| Speed on a Tesla T4 (full pipeline) | 3.9 ms/image | 3.9 ms/image |
| Parameters / GFLOPs | 3.1 M / 8.6 | **2.4 M / 5.4** |
| Training (50 epochs, T4) | 3.41 h | 3.75 h |

- **YOLO26n raises about a third fewer false alarms** while catching a similar share of fires. On paired per-image results, 84 images are right only for YOLO26n and 52 only for YOLOv8n: **exact McNemar p = 0.0076**, significant at the 5% level.
- At a stricter setting (≤ 1% false alarms), YOLO26n still catches **91.7%** of smoke/fire images vs **86.6%** for YOLOv8n.
- Both models are equally fast on the T4; YOLO26n is 24% smaller.
- Honest limits: both miss tiny distant smoke, and at night YOLO26n misses slightly more smoke (26 vs 20 of 399).

![Qualitative comparison](results/qualitative.png)

*Rows: daytime fire, tiny distant smoke (both models miss it), low light, background (a cloud triggers a weak smoke box). Columns: ground truth, YOLOv8n, YOLO26n.*

## 1. Problem

The first minutes of a wildfire decide whether it stays small. Camera networks already watch many forests, but no one can inspect every image from every camera, every minute. A detector can take that first look and point a human operator to the few images that need attention.

For an alarm, **missed fires** are the costliest error, but **false alarms** make people stop trusting the system. So both are measured.

## 2. Data

[D-Fire](https://github.com/gaiasd/DFireDataset) (Venâncio et al., 2022), via its [Kaggle copy](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo). Classes: `0 = smoke`, `1 = fire`. About 46% of images are background.

| Split | Images | Used for |
| --- | --- | --- |
| Train | 14,122 | learning |
| Validation | 3,099 | best epoch, early stopping |
| Test | 4,306 | final evaluation only |

**Night subset.** D-Fire has no day/night label, so test images with mean grey level < 60 (of 255) form a low-light subset: 788 images (399 smoke, 527 fire, 229 background).

## 3. Method

**Models.** Both are nano-size, COCO-pretrained, one-stage detectors.
- **YOLOv8n:** anchor-free, box regression with Distribution Focal Loss (DFL), duplicate boxes removed by non-maximum suppression (NMS).
- **YOLO26n:** removes DFL and is trained end-to-end without NMS. It adds ProgLoss, STAL (small-target-aware label assignment, relevant for early smoke) and the MuSGD optimizer.

**Fair comparison.** Same splits, pre-training, 50 epochs (patience 15), image size 640, batch 16, seed 42, one Tesla T4 in Google Colab, same evaluation code and threshold. Checkpoints are saved to Google Drive every epoch, so a disconnect resumes from `last.pt`. (YOLO26n's free GPU quota ran out at epoch 48; it resumed on a paid T4, the same hardware.)

**Evaluation.**
- Box level: precision, recall, mAP@0.5, mAP@0.5:0.95, confusion matrix at confidence 0.25
- Image level (alarm): caught, false-alarm rate, Wilson 95% intervals
- Paired comparison: exact McNemar test on per-image correctness
- Operating curve: alarm threshold swept 0.25 → 0.95, to see the trade-off without re-running the models

## 4. Results

**Confusion matrix (YOLOv8n, test, conf 0.25).** Smoke and fire are almost never confused with each other (8 and 13 boxes). The errors are object vs background. YOLO26n has fewer errors in every background cell (e.g. 481 vs 621 false smoke boxes).

<img src="results/confusion_matrix_test_counts.png" width="420">

**Training curves.** YOLO26n leads from about epoch 5, and both level off after epoch 40, so 50 epochs was enough. (The loss values aren't comparable across models: they use different box losses.)

![Training curves](results/curves.png)

**Alarm operating curve.** Higher and further left is better. YOLO26n is ahead except at extremely strict settings (< 0.3% false alarms).

<img src="results/operating_curve.png" width="480">

## 5. Two bugs caught by sanity checks

1. **The pilot "worked" but learned nothing** (mAP 0.0007). Ultralytics' `fraction=0.05` takes the *first* 5% of files, and D-Fire's first files are almost all background: 704 of 706 images. The fix was a seeded random sample, and mAP rose to 0.461. A regression test now guards it.
2. **Identical night results for two different models.** A file search matched the YOLO26n weights for both models. The notebook now uses explicit weight paths and prints them.

The lesson: a pipeline can run without errors and still be wrong. Check that results are plausible.

## 6. Repository structure

```
├── wildfire/            # Python package: data, metrics, timing, night subset, statistics, plots
├── check_data.py        # 1. download data, write data.yaml, check splits
├── train.py             # 2. train (resumes after disconnect, retries on GPU out-of-memory)
├── evaluate.py          # 3. test metrics, confusion matrix, alarm metrics, speed
├── night_test.py        # 4. low-light subset test
├── compare.py           # 5. comparison table across models
├── analysis.py          # 6. Wilson intervals, McNemar test, operating curve
├── make_figures.py      # 7. report figures
├── training_time.py     #    training-time summary
├── notebooks/           # 01 pilot, 02 YOLOv8n full run, 03 YOLO26n comparison
├── report/              # technical report (LaTeX source + PDF)
├── results/             # figures from the runs
└── tests/               # 21 unit tests, run on every push by GitHub Actions
```

## 7. How to run

Open [`notebooks/03_yolo26_comparison.ipynb`](notebooks/03_yolo26_comparison.ipynb) in Google Colab with a **T4 GPU** and run the steps top to bottom. Or from the command line:

```bash
git clone https://github.com/MayThetKhine/wildfire-smoke-and-fire-detection.git
cd wildfire-smoke-and-fire-detection && pip install -r requirements.txt
RUNS=/content/drive/MyDrive/wildfire_project/runs     # on Drive, so a disconnect loses nothing

python check_data.py --download --out outputs
python train.py --data outputs/data.yaml --model yolov8n.pt --project $RUNS --name full_yolov8n
python train.py --data outputs/data.yaml --model yolo26n.pt --project $RUNS --name full_yolo26n
python evaluate.py --weights $RUNS/full_yolo26n/weights/best.pt --data outputs/data.yaml --out results/yolo26n
python night_test.py --data outputs/data.yaml --out results/night \
    --weights yolov8n=$RUNS/full_yolov8n/weights/best.pt yolo26n=$RUNS/full_yolo26n/weights/best.pt
python analysis.py --out results/analysis \
    --preds yolov8n=results/yolov8n/image_level_predictions_test.csv yolo26n=results/yolo26n/image_level_predictions_test.csv
```

**Tests:** `pytest -q` (no GPU or dataset needed). They cover label parsing, the confusion-matrix orientation, metrics checked against hand calculations, the statistics, and regression tests for the bugs above.

## 8. Limitations and next steps

- Test images come from the same sources as training images, so a new camera network will likely score lower.
- One training run per model (seed 42); the intervals cover test sampling, not training randomness.
- "Night" is a brightness proxy, and dark images mostly show bright flames, not faint night smoke.
- Single images only; smoke motion across frames isn't used.
- **Next:** test on real camera sequences (FIgLib) to measure minutes-to-alarm, compare a transformer detector (RF-DETR), add thermal images for night, and try several seeds.

## Citation

Venâncio, Lisboa, Barbosa. *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices.* Neural Computing and Applications, 2022.
