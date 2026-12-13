"""Step 3: evaluate trained weights on the held-out test set.

Writes per-class metrics, the confusion matrix, image-level (alarm) metrics and speed.

    python evaluate.py --weights runs/full_yolov8n/weights/best.pt --data outputs/data.yaml --out results
"""

import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import yaml

from wildfire import CLASS_NAMES
from wildfire.data import list_images, read_classes
from wildfire.metrics import detection_confusion, image_level_metrics, per_class_from_confusion
from wildfire.plots import confusion_matrix_png, image_level_png


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="data.yaml written by check_data.py")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold for an alarm")
    ap.add_argument("--chunk", type=int, default=200, help="images per prediction chunk (keeps RAM low)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    # 1. Object-level metrics (Ultralytics): precision, recall, mAP50, mAP50-95
    m = model.val(data=args.data, split=args.split, plots=True, project=str(out),
                  name=f"ultralytics_{args.split}", exist_ok=True)
    rows = []
    for i, name in CLASS_NAMES.items():
        p, r, ap50, ap5095 = m.box.class_result(i)
        rows.append(dict(cls=name, precision=p, recall=r, f1=_f1(p, r), mAP50=ap50, mAP50_95=ap5095))
    rows.append(dict(cls="all", precision=m.box.mp, recall=m.box.mr, f1=_f1(m.box.mp, m.box.mr),
                     mAP50=m.box.map50, mAP50_95=m.box.map))
    per_class = pd.DataFrame(rows).set_index("cls").round(3)
    per_class.to_csv(out / f"metrics_per_class_{args.split}.csv")
    print(per_class.to_string())

    # 2. Confusion matrix (rows = true, columns = predicted).
    # model.val() above runs at conf=0.001 so mAP covers the full precision-recall curve, but a
    # confusion matrix at that threshold counts thousands of low-confidence boxes as false alarms.
    # Re-run validation at the alarm threshold just for the matrix.
    m_cm = model.val(data=args.data, split=args.split, conf=args.conf, plots=True, project=str(out),
                     name=f"confusion_{args.split}_conf{args.conf}", exist_ok=True)
    cm = detection_confusion(m_cm.confusion_matrix.matrix)
    cm.to_csv(out / f"confusion_matrix_{args.split}.csv")
    confusion_matrix_png(cm, out / f"confusion_matrix_{args.split}_counts.png")
    confusion_matrix_png(cm, out / f"confusion_matrix_{args.split}_normalized.png", normalize=True)
    print("\n" + cm.to_string())
    print("\n" + per_class_from_confusion(cm).round(3).to_string())

    # 3. Image-level metrics: did the model raise the alarm on each image?
    root = Path(yaml.safe_load(Path(args.data).read_text())["path"])
    images = list_images(root / args.split / "images")
    records = []
    for start in range(0, len(images), args.chunk):
        chunk = [str(p) for p in images[start:start + args.chunk]]
        for r in model.predict(chunk, conf=args.conf, stream=True, verbose=False):
            pred, gt = set(r.boxes.cls.int().tolist()), set(read_classes(r.path))
            records.append(dict(image=Path(r.path).name, gt_smoke=0 in gt, gt_fire=1 in gt,
                                pred_smoke=0 in pred, pred_fire=1 in pred,
                                max_conf=float(r.boxes.conf.max()) if len(r.boxes) else 0.0))
        gc.collect()
        print(f"  {min(start + args.chunk, len(images))}/{len(images)} images")
    per_image = pd.DataFrame(records)
    per_image.to_csv(out / f"image_level_predictions_{args.split}.csv", index=False)
    img_metrics = image_level_metrics(per_image).round(3)
    img_metrics.to_csv(out / f"metrics_image_level_{args.split}.csv")
    image_level_png(img_metrics, out / f"confusion_matrix_image_level_{args.split}.png")
    print("\n" + img_metrics.to_string())

    # 4. Speed (ms per image) and summary
    total_ms = m.speed["preprocess"] + m.speed["inference"] + m.speed["postprocess"]
    summary = dict(weights=args.weights, split=args.split, conf=args.conf,
                   speed_ms=dict(m.speed, total=round(total_ms, 2)), fps=round(1000 / total_ms, 1),
                   per_class=per_class.reset_index().to_dict("records"),
                   image_level=img_metrics.reset_index().to_dict("records"))
    (out / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nSpeed: {total_ms:.1f} ms per image ({1000 / total_ms:.0f} FPS). Results in {out}/")


def _f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


if __name__ == "__main__":
    main()
