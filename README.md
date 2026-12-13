# Wildfire Smoke and Fire Detection with YOLOv8n and YOLO26n

An object detection model that finds **smoke** and **fire** in camera images, trained on the D-Fire dataset with YOLOv8n in Google Colab (free tier, Tesla T4 GPU).

**Test results on 4,306 images the model never saw:**

| As an alarm system (is there smoke or fire in this image?) | Result |
| --- | --- |
| Smoke or fire images caught | **95.7%** (2,203 of 2,301) |
| False alarms on images with no smoke or fire | **2.8%** (56 of 2,005) |
| Speed | about 3–5 ms per image on a Tesla T4 |

| Box detection | Pilot (2,000 images, 5 epochs) | Full model (14,101 images, 50 epochs), test set |
| --- | --- | --- |
| Precision | 0.524 | **0.763** |
| Recall | 0.474 | **0.690** |
| mAP50 | 0.461 | **0.752** |
| mAP50-95 | 0.213 | **0.432** |

Pilot figures are on the validation set.

**YOLOv8n vs YOLO26n** (same data and settings, test set; alarm threshold 0.25). Details in [section 6](#6-yolov8n-vs-yolo26n-and-the-night-test).

| | YOLOv8n | YOLO26n |
| --- | --- | --- |
| mAP50 | 0.752 | **TBD** |
| Smoke or fire images caught | 95.7% | **TBD** |
| False-alarm rate | 2.8% | **TBD** |
| Night subset: images caught | 99.3% | **TBD** |
| Training time (50 epochs, T4) | 3.41 h | **TBD** |

---

## 1. Problem

**Why this project.** I moved to Canada from Myanmar in January 2026. In my first summer in the Okanagan Valley, the [Bradley Creek wildfire](https://www.cp24.com/news/canada/2026/08/05/it-looked-like-a-war-zone-okanagan-chief-describes-devastation-after-bc-wildfire/) near Vernon destroyed about 230 homes, and the [Bald Range fire](https://en.wikipedia.org/wiki/Bald_Range_fire) near Summerland burned 5,000 hectares within three hours of being noticed. British Columbia is already [expanding a smoke-detection camera network](https://news.gov.bc.ca/releases/2025FOR0024-000562); this project explores the AI that such cameras need.

Wildfires spread fast, and the first minutes decide whether a fire stays small. Cameras already watch many forests, but people cannot watch every feed all day. This project trains a detector that draws a box around smoke or fire in each image, so a system can raise an alert automatically.

For early warning, **missed fires** (false negatives) are the most costly error, but too many **false alarms** (false positives) make operators ignore the system. The evaluation therefore measures both.

## 2. Data

[D-Fire dataset](https://github.com/gaiasd/DFireDataset) (Venâncio et al., 2022), using its ready-to-use [Kaggle copy](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo).

- 21,527 images from surveillance cameras, the web and public wildfire datasets
- YOLO-format labels: one line per box, `class x_center y_center width height`, normalized to 0–1
- Classes: `0 = smoke`, `1 = fire`
- About 46% of images are background (no smoke or fire)

| Split | Images | Used for |
| --- | --- | --- |
| Train | 14,122 (14,101 readable) | learning |
| Validation | 3,099 (3,094 readable) | choosing the best epoch, early stopping |
| Test | 4,306 | final evaluation only, never seen in training |

**Data checks before training:** the original `data.yaml` points to the uploader's machine and the Kaggle folder is read-only, so a new YAML is written with the correct paths. A script then confirms every split folder exists with the expected image count, and a visual check draws the ground-truth boxes on random images to confirm class 0 sits on smoke and class 1 on fire.

**Note:** Ultralytics skipped 21 train and 5 validation images as "corrupt". It tried to repair their JPEG data but could not write to the read-only folder. That is 26 of about 17,200 images (0.15%), so the effect on results is negligible.

## 3. The sampling bug and the fix

**Symptom.** The first pilot run used `fraction=0.05` to train quickly on 5% of the data. After 3 epochs, mAP50 was **0.0007**: the model had learned nothing.

**Investigation.** The pipeline itself ran without errors, so the result, not the code, was the clue. The training log showed the selected subset was **706 images, 704 of them background**. Only 2 images had any smoke or fire to learn from.

**Root cause.** Ultralytics' `fraction` argument takes the **first** N% of the file list, not a random sample. In this dataset the files are sorted by name, and the first files are almost all background images.

**Fix.** Draw a random sample with a fixed seed and pass YOLO a text file of image paths:

```python
random.seed(42)                                   # reproducible
files = sorted(os.listdir(f"{base}/train/images"))
subset = random.sample(files, 2000)
with open("/content/train_subset.txt", "w") as f:
    for name in subset:
        f.write(f"{base}/train/images/{name}\n")
# data.yaml: train: /content/train_subset.txt
```

**Verification.** The new log showed 1,997 images with 917 backgrounds (46%, matching the full dataset), and mAP50 rose to **0.461** after 5 epochs. The full run then trains on all images, so it does not need `fraction` at all.

**Lesson.** A pipeline that runs without errors can still be wrong. Checking the data the model actually received exposed the bug.

## 4. Full training

```python
model = YOLO("yolov8n.pt")            # COCO-pretrained, 3.0 M parameters
model.train(data=DATA_YAML, epochs=50, patience=15, imgsz=640, batch=16,
            workers=2, cache=False, amp=True, seed=42,
            project=f"{PROJECT}/runs", name="full_yolov8n")
```

| Decision | Reason |
| --- | --- |
| YOLOv8n | smallest, fastest YOLOv8; trains on a free GPU and suits low-cost cameras |
| 50 epochs, patience 15 | enough to converge; early-stops if validation stops improving |
| `cache=False`, `workers=2`, `amp=True` | keeps memory inside free-Colab limits |
| `seed=42` | reproducible run |
| Output saved to Google Drive | Colab deletes `/content` on disconnect; training **resumes from `last.pt`** automatically |

**Training time and resources** (logged every epoch with Ultralytics callbacks):

- Total: **3.41 hours** for 50 epochs, about **4.1 min per epoch** (3.9 min for the last 10, when mosaic augmentation turns off)
- Peak GPU memory: **3.2 GB** of 15 GB; system RAM about 43%
- Validation mAP50 by epoch: 0.599 (10), 0.700 (20), 0.742 (30), 0.764 (40), 0.765 (50). It levelled off after about epoch 40, so more epochs would add little.

## 5. Results

### Validation set (from training)

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| all | 0.775 | 0.696 | 0.766 | 0.449 |
| smoke | 0.817 | 0.761 | 0.822 | 0.514 |
| fire | 0.732 | 0.631 | 0.710 | 0.384 |

Smoke scores higher than fire: fire boxes are often small and numerous, so more of them are missed.

**Speed:** 3.4 ms per image during training validation and 5.0 ms in the test run, on a Tesla T4: about 200–290 FPS, well above real-time video (30 FPS). Speed varies between Colab sessions.

### Test set (4,306 held-out images)

The test images were never used for training or for choosing the best epoch.

| Class | Precision | Recall | F1 | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| all | 0.763 | 0.690 | 0.725 | 0.752 | 0.432 |
| smoke | 0.805 | 0.768 | 0.786 | 0.813 | 0.502 |
| fire | 0.720 | 0.612 | 0.662 | 0.690 | 0.362 |

Test mAP50 (0.752) is close to validation (0.766), so the model did not overfit to the validation set. It is also in line with a [publicly released YOLOv8n trained on D-Fire](https://huggingface.co/rabahdev/fire-smoke-yolov8n), whose model card reports 0.754 on the same test split.

**Image level** (an image counts as flagged if the model draws at least one box with confidence ≥ 0.25):

| Task | TP | FP | FN | TN | Precision | Recall | False-alarm rate | Miss rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Smoke | 1,949 | 93 | 132 | 2,132 | 0.954 | 0.937 | 4.2% | 6.3% |
| Fire | 1,038 | 50 | 77 | 3,141 | 0.954 | 0.931 | 1.6% | 6.9% |
| **Any (alarm)** | **2,203** | **56** | **98** | **1,949** | **0.975** | **0.957** | **2.8%** | **4.3%** |

Box-level recall (0.69) is lower than image-level recall (0.96) because an image often contains several fire boxes, and finding one of them is enough to raise the alarm.

**Data issues found:** Ultralytics skipped 15 of the 4,306 test images (0.35%). Eleven could not be read from the read-only folder, and four have label coordinates outside the image (for example `1.0296875`, where the maximum is 1.0): labelling errors in the dataset itself.

**Confusion matrix** (detections at confidence 0.25, rows = true class, columns = predicted):

![Confusion matrix](results/confusion_matrix_test_counts.png)

**TBD: one sentence on the main confusion.** Note: an earlier version was computed at Ultralytics' mAP threshold of 0.001, which counted tens of thousands of near-zero-confidence boxes as background false alarms. `evaluate.py` now re-runs validation at the alarm threshold for the matrix.

## 6. YOLOv8n vs YOLO26n and the night test

**Why YOLO26n.** It is the newest Ultralytics model, the same nano size class as YOLOv8n (2.4 M vs 3.0 M parameters) and is designed for small objects, like a first wisp of smoke. Both models were trained with identical settings: 50 epochs, patience 15, image size 640, batch 16, seed 42, one Tesla T4.

**Night test.** D-Fire has no day/night label, so test images with mean brightness below 60 (grey level, 0–255) are used as a low-light subset: 788 of 4,306 images (399 smoke, 527 fire, 229 background).

| Metric | YOLOv8n | YOLO26n |
| --- | --- | --- |
| Parameters | 3.0 M | 2.4 M |
| mAP50 / mAP50-95 | 0.752 / 0.432 | **TBD** / **TBD** |
| Smoke / fire mAP50 | 0.813 / 0.690 | **TBD** / **TBD** |
| Images caught (day test set) | 95.7% | **TBD** |
| False-alarm rate (day test set) | 2.8% | **TBD** |
| Images caught (night subset) | 99.3% | **TBD** |
| False-alarm rate (night subset) | 3.9% | **TBD** |
| Speed (ms per image, T4) | **TBD** | **TBD** |
| Epochs run / training time | 50 / 3.41 h | **TBD** / **TBD** |

![Comparison](results/comparison/comparison.png)

**Key findings: TBD** (2–3 bullets: which model catches more fires, which has fewer false alarms, how much accuracy drops at night).

## 7. Repository structure

```
├── wildfire/                 # Python package
│   ├── data.py               # data.yaml, split checks, label reading, seeded random subset (the bug fix)
│   ├── metrics.py            # detection confusion matrix, per-class and image-level (alarm) metrics
│   ├── timing.py             # per-epoch time and memory log (Ultralytics callbacks) and summary
│   ├── night.py              # image brightness and the night subset
│   ├── stats.py              # Wilson intervals, McNemar test, operating curve
│   └── plots.py              # confusion matrices, training-time and comparison charts
├── check_data.py             # step 1: write data.yaml, check every split
├── train.py                  # step 2: train, resume after a disconnect, retry on GPU out-of-memory
├── evaluate.py               # step 3: test-set metrics, confusion matrix, alarm metrics, speed
├── training_time.py          # step 4: training-time summary and chart
├── night_test.py             # step 5: low-light subset test for one or more models
├── compare.py                # step 6: comparison table and chart across models
├── make_figures.py           # step 7: paper figures (samples, qualitative, curves, PR)
├── analysis.py               # step 8: confidence intervals, McNemar test, alarm operating curve
├── tests/                    # 21 unit tests (pytest), no GPU or dataset needed
├── notebooks/                # Colab notebooks: pilot, full run, YOLO26n comparison
├── results/                  # charts and CSVs from the runs
└── .github/workflows/        # runs the tests on every push
```

## 8. How to run

In Google Colab (Runtime → Change runtime type → **T4 GPU**):

```bash
!git clone https://github.com/MayThetKhine/wildfire-smoke-and-fire-detection.git
%cd wildfire-smoke-and-fire-detection
!pip install -q -r requirements.txt

from google.colab import drive; drive.mount('/content/drive')
RUNS = "/content/drive/MyDrive/wildfire_project/runs"   # on Drive, so a disconnect loses nothing

!python check_data.py --download --out outputs
!python train.py --data outputs/data.yaml --model yolov8n.pt --epochs 50 --project $RUNS
!python evaluate.py --weights $RUNS/full_yolov8n/weights/best.pt --data outputs/data.yaml --out results
!python training_time.py --run $RUNS/full_yolov8n --epochs 50 --out results
```

- If Colab disconnects, run the same `train.py` command again: it resumes from `last.pt`.
- Pilot on a random subset: `python train.py --data outputs/data.yaml --subset 2000 --epochs 5 --name pilot`
- YOLO26n comparison and night test (or run `notebooks/03_yolo26_comparison.ipynb` top to bottom):

```bash
!python train.py --data outputs/data.yaml --model yolo26n.pt --project $RUNS --name full_yolo26n
!python evaluate.py --weights $RUNS/full_yolo26n/weights/best.pt --data outputs/data.yaml --out results/yolo26n
!python night_test.py --data outputs/data.yaml --out results/night \
    --weights yolov8n=$RUNS/full_yolov8n/weights/best.pt yolo26n=$RUNS/full_yolo26n/weights/best.pt
!python compare.py --out results/comparison --night results/night/night_summary.csv \
    --runs yolov8n=results/yolov8n:$RUNS/full_yolov8n yolo26n=results/yolo26n:$RUNS/full_yolo26n
```

- Other models: `--model yolov8s.pt`, `--model rtdetr-l.pt`.

### Tests

```bash
pytest -q
```

The tests check the parts that are easy to get wrong without noticing: label parsing and split counts, that a missing split fails early, the confusion-matrix orientation, precision and recall computed by hand, alarm metrics with no division by zero, and the time log. Two are **regression tests for real bugs** found in this project: the `fraction` sampling bug (a random subset must contain smoke and fire images in the dataset's proportion), and an extra "epoch 51/50" row that the timing log wrote during the final validation.

## 9. Limitations and next steps

- Test images come from the same sources as the training images, so accuracy on a new camera network may be lower.
- Single images only; smoke movement across video frames is not used.
- The night subset uses brightness as a stand-in for time of day; it is not a true day/night label.
- Next: test on real wildfire-camera sequences (FIgLib) to measure how many minutes after smoke appears the alarm is raised; compare a transformer detector (RF-DETR or RT-DETR); add thermal images for night detection; try `imgsz=960` for small distant smoke.

## Citation

Pedro Vinícius Almeida Borges de Venâncio, Adriano Chaves Lisboa, Adriano Vilela Barbosa. *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices.* Neural Computing and Applications, 2022.
