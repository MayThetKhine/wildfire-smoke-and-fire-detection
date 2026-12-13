"""Step 5: how well do the models work in low light?

Picks the darkest test images (mean grey level below --threshold), then scores each model's
alarm decisions on that subset only.

    python night_test.py --data outputs/data.yaml --out results/night \
        --weights yolov8n=runs/full_yolov8n/weights/best.pt yolo26n=runs/full_yolo26n/weights/best.pt
"""

import argparse
import gc
from pathlib import Path

import pandas as pd
import yaml

from wildfire.data import read_classes
from wildfire.metrics import image_level_metrics
from wildfire.night import brightness_table, night_subset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=60.0, help="mean grey level (0-255) below which an image counts as night")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--out", default="results/night")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(yaml.safe_load(Path(args.data).read_text())["path"])
    table_csv = out / f"brightness_{args.split}.csv"
    if table_csv.exists():
        table = pd.read_csv(table_csv)
    else:
        table = brightness_table(root / args.split / "images")
        table.to_csv(table_csv, index=False)
    night = night_subset(table, args.threshold)
    night.to_csv(out / "night_images.csv", index=False)
    print(f"{len(night)} of {len(table)} {args.split} images are darker than {args.threshold}: "
          f"{int(night.has_smoke.sum())} with smoke, {int(night.has_fire.sum())} with fire, "
          f"{int(night.background.sum())} background")

    summary = []
    for pair in args.weights:
        name, path = pair.split("=", 1)
        model, records = YOLO(path), []
        paths = night.image.tolist()
        for start in range(0, len(paths), args.chunk):
            for r in model.predict(paths[start:start + args.chunk], conf=args.conf, stream=True, verbose=False):
                pred, gt = set(r.boxes.cls.int().tolist()), set(read_classes(r.path))
                records.append(dict(image=Path(r.path).name, gt_smoke=0 in gt, gt_fire=1 in gt,
                                    pred_smoke=0 in pred, pred_fire=1 in pred))
            gc.collect()
        metrics = image_level_metrics(pd.DataFrame(records)).round(3)
        metrics.to_csv(out / f"night_metrics_{name}.csv")
        print(f"\n{name}\n{metrics.to_string()}")
        summary.append(metrics.loc["any"].rename(name))
    pd.DataFrame(summary).to_csv(out / "night_summary.csv")
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
