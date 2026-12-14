"""Step 7: paper figures - dataset samples, qualitative comparison and precision-recall curves.

    python make_figures.py --data outputs/data.yaml --out results/figures \
        --night-csv results/night/night_images.csv \
        --pred-csv results/yolov8n/image_level_predictions_test.csv \
        --weights yolov8n=runs/full_yolov8n/weights/best.pt yolo26n=runs/full_yolo26n/weights/best.pt
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from wildfire.data import label_path

COLORS = {0: (170, 170, 170), 1: (40, 60, 220)}  # BGR: smoke grey, fire red
NAMES = {0: "smoke", 1: "fire"}
TILE_W, TILE_H = 420, 300


def read_boxes(img_path):
    """Ground-truth boxes as (cls, x1, y1, x2, y2) in 0-1 coordinates."""
    lp = label_path(img_path)
    out = []
    if lp.exists():
        for line in lp.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                c, x, y, w, h = int(float(p[0])), *map(float, p[1:])
                out.append((c, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return out


def tile(img_path, boxes, title, scores=None):
    """Image letterboxed to one tile, with boxes and a title bar."""
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    s = min(TILE_W / w, (TILE_H - 28) / h)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((TILE_H, TILE_W, 3), 255, np.uint8)
    oy, ox = 28 + (TILE_H - 28 - img.shape[0]) // 2, (TILE_W - img.shape[1]) // 2
    canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
    for k, (c, x1, y1, x2, y2) in enumerate(boxes):
        p1 = (ox + int(x1 * img.shape[1]), oy + int(y1 * img.shape[0]))
        p2 = (ox + int(x2 * img.shape[1]), oy + int(y2 * img.shape[0]))
        cv2.rectangle(canvas, p1, p2, COLORS[c], 2, cv2.LINE_AA)
        label = NAMES[c] + (f" {scores[k]:.2f}" if scores is not None else "")
        cv2.putText(canvas, label, (p1[0] + 2, max(p1[1] - 4, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLORS[c], 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return canvas


def grid(rows, gap=6):
    """Stack a list of rows (lists of equal-size tiles) with white gaps."""
    white_v = np.full((TILE_H, gap, 3), 255, np.uint8)
    lines = []
    for r in rows:
        parts = []
        for t in r:
            parts += [t, white_v]
        lines.append(np.hstack(parts[:-1]))
    white_h = np.full((gap, lines[0].shape[1], 3), 255, np.uint8)
    out = []
    for ln in lines:
        out += [ln, white_h]
    return np.vstack(out[:-1])


def label_cell(text, h=TILE_H, w=150):
    """White cell with a model name, for the left column of the paper-style grid."""
    cell = np.full((h, w, 3), 255, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.75, 1)
    cv2.putText(cell, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_DUPLEX, 0.75, (30, 30, 30), 1, cv2.LINE_AA)
    return cell


def qualitative_rows(models, picks, conf, out, gap=6):
    """Paper-style grid: one row per model, one column per test image (like Choi et al., Fig. 5)."""
    rows = []
    for name, model in models.items():
        cells = [label_cell({"yolov8n": "YOLOv8n", "yolo26n": "YOLO26n"}.get(name, name))]
        for title, img in picks:
            boxes, scores = predict_boxes(model, img, conf)
            cells += [np.full((TILE_H, gap, 3), 255, np.uint8), tile(img, boxes, title, scores)]
        rows.append(np.hstack(cells))
    out_img = rows[0]
    for r in rows[1:]:
        out_img = np.vstack([out_img, np.full((gap, r.shape[1], 3), 255, np.uint8), r])
    cv2.imwrite(str(out), out_img)


def predict_boxes(model, img_path, conf):
    r = model.predict(str(img_path), conf=conf, verbose=False)[0]
    h, w = r.orig_shape
    xyxy = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
    boxes = [(int(c), x1 / w, y1 / h, x2 / w, y2 / h)
             for c, (x1, y1, x2, y2) in zip(r.boxes.cls.int().tolist(), xyxy)]
    return boxes, r.boxes.conf.cpu().numpy().tolist()


def pick_examples(pred_csv, night_csv, images_dir, seed=42):
    """Four rows for the qualitative figure: hit, missed/faint smoke, night, false alarm."""
    rng = random.Random(seed)
    p = pd.read_csv(pred_csv)
    p["gt_any"], p["pred_any"] = p.gt_smoke | p.gt_fire, p.pred_smoke | p.pred_fire
    night = set(Path(x).name for x in pd.read_csv(night_csv).image) if night_csv else set()
    day = p[~p.image.isin(night)]

    def one(df, fallback):
        df = df if len(df) else fallback
        return rng.choice(df.image.tolist())

    picks = [
        ("Correct detection (day)", one(day[day.gt_fire & day.gt_smoke & day.pred_any], day[day.gt_any & day.pred_any])),
        ("Faint / small smoke", one(day[day.gt_smoke & ~day.gt_fire & ~day.pred_smoke], day[day.gt_smoke])),
        ("Low light", one(p[p.image.isin(night) & p.gt_any], p[p.gt_any])),
        ("Background: possible false alarm", one(p[~p.gt_any & p.pred_any], p[~p.gt_any])),
    ]
    return [(title, Path(images_dir) / name) for title, name in picks]


def samples_figure(images_dir, night_csv, out, seed=42):
    rng = random.Random(seed)
    imgs = sorted(Path(images_dir).iterdir())
    labelled = [p for p in imgs if read_boxes(p)]
    night = [Path(x) for x in pd.read_csv(night_csv).image] if night_csv else []
    night = [p for p in night if read_boxes(p)] or labelled
    day = [p for p in labelled if p not in set(night)]
    rows = [[tile(p, read_boxes(p), "Day") for p in rng.sample(day, 3)],
            [tile(p, read_boxes(p), "Low light") for p in rng.sample(night, min(3, len(night)))]]
    while len(rows[1]) < 3:
        rows[1].append(np.full((TILE_H, TILE_W, 3), 255, np.uint8))
    cv2.imwrite(str(out), grid(rows))


def pr_figure(models, data, out, work):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name, model in models.items():
        # plots=True is needed: Ultralytics only stores the curve values when plotting
        m = model.val(data=data, split="test", plots=True, verbose=False, project=str(work), name=f"pr_{name}", exist_ok=True)
        px, py = m.box.curves_results[0][0], m.box.curves_results[0][1]  # recall, precision per class
        ax.plot(px, np.asarray(py).mean(0), lw=2, label=f"{name} (mAP@0.5 {m.box.map50:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def curves_figure(run_dirs, out):
    """Validation mAP@0.5 and training box loss per epoch for each run (from Ultralytics results.csv)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.8))
    for name, run in run_dirs.items():
        df = pd.read_csv(Path(run) / "results.csv")
        df.columns = [c.strip() for c in df.columns]
        a1.plot(df["epoch"], df["metrics/mAP50(B)"], lw=2, label=name)
        a2.plot(df["epoch"], df["train/box_loss"], lw=2, label=name)
    a1.set(xlabel="Epoch", ylabel="Validation mAP@0.5")
    a2.set(xlabel="Epoch", ylabel="Training box loss")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    a1.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", nargs="+", required=True, help="name=path pairs, in column order")
    ap.add_argument("--pred-csv", required=True, help="image_level_predictions_test.csv of the first model")
    ap.add_argument("--night-csv", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_dir pairs holding results.csv, for the training-curve figure")
    ap.add_argument("--skip-pr", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images_dir = Path(yaml.safe_load(Path(args.data).read_text())["path"]) / "test" / "images"
    models = {k: YOLO(v) for k, v in (w.split("=", 1) for w in args.weights)}

    samples_figure(images_dir, args.night_csv, out / "samples.png")
    print("saved samples.png")

    picks = pick_examples(args.pred_csv, args.night_csv, images_dir)
    rows = []
    for title, img in picks:
        row = [tile(img, read_boxes(img), f"{title}: ground truth")]
        for name, model in models.items():
            boxes, scores = predict_boxes(model, img, args.conf)
            row.append(tile(img, boxes, name, scores))
        rows.append(row)
    cv2.imwrite(str(out / "qualitative.png"), grid(rows))
    print("saved qualitative.png")
    short = {"Correct detection (day)": "Daylight", "Faint / small smoke": "Faint smoke",
             "Low light": "Low light", "Background: possible false alarm": "No fire (false alarm?)"}
    qualitative_rows(models, [(short[t], i) for t, i in picks[:3]], args.conf, out / "qualitative_rows.png")
    print("saved qualitative_rows.png")

    if args.runs:
        curves_figure(dict(r.split("=", 1) for r in args.runs), out / "curves.png")
        print("saved curves.png")

    if not args.skip_pr:
        pr_figure(models, args.data, out / "pr_curves.png", out / "_val")
        print("saved pr_curves.png")


if __name__ == "__main__":
    main()
