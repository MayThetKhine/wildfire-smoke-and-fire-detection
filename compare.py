"""Step 6: one comparison table (and chart) across models.

    python compare.py --runs yolov8n=results/yolov8n:runs/full_yolov8n yolo26n=results/yolo26n:runs/full_yolo26n \
        --night results/night/night_summary.csv --out results/comparison
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from wildfire.plots import comparison_png


def load_row(name, results_dir, run_dir, split="test"):
    s = json.loads((Path(results_dir) / f"summary_{split}.json").read_text())
    pc = {r["cls"]: r for r in s["per_class"]}
    il = {r["task"]: r for r in s["image_level"]}
    row = dict(model=name, mAP50=pc["all"]["mAP50"], mAP50_95=pc["all"]["mAP50_95"],
               smoke_mAP50=pc["smoke"]["mAP50"], fire_mAP50=pc["fire"]["mAP50"],
               fires_caught=il["any"]["recall"], false_alarm_rate=il["any"]["false_alarm_rate"],
               ms_per_image=s["speed_ms"]["total"])
    log = Path(run_dir) / "training_time_log.csv"
    if log.exists():
        t = pd.read_csv(log)
        t.columns = [c.lower() for c in t.columns]
        row.update(epochs_run=int(t.epoch.max()), train_hours=round(t.epoch_seconds.sum() / 3600, 2))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="name=results_dir:run_dir")
    ap.add_argument("--night", help="night_summary.csv from night_test.py")
    ap.add_argument("--out", default="results/comparison")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.runs:
        name, dirs = spec.split("=", 1)
        results_dir, run_dir = dirs.split(":", 1)
        rows.append(load_row(name, results_dir, run_dir))
    table = pd.DataFrame(rows).set_index("model")
    if args.night:
        night = pd.read_csv(args.night, index_col=0)
        table["night_fires_caught"] = night["recall"]
        table["night_false_alarm_rate"] = night["false_alarm_rate"]
    table = table.round(3)
    table.to_csv(out / "comparison.csv")
    (out / "comparison.md").write_text(table.to_markdown())
    comparison_png(table, out / "comparison.png")
    print(table.to_string())


if __name__ == "__main__":
    main()
