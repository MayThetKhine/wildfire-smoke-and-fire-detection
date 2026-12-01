"""Step 4: summarize training time and memory from the per-epoch log.

    python training_time.py --run runs/full_yolov8n --epochs 50 --train-images 14101 --out results
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from wildfire.plots import training_time_png
from wildfire.timing import load_time_log, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run folder (holds results.csv and training_time_log.csv)")
    ap.add_argument("--epochs", type=int, default=50, help="epochs planned")
    ap.add_argument("--train-images", type=int, default=14101)
    ap.add_argument("--log", default=None, help="time log, if not inside --run")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Path(args.log) if args.log else run / "training_time_log.csv"

    summary = summarize(log, run / "results.csv", args.epochs, args.train_images)
    (out / "training_time_summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(f"{k:22s} {v}")

    results = pd.read_csv(run / "results.csv")
    results.columns = results.columns.str.strip()
    time_log = load_time_log(log)
    training_time_png(time_log, results, summary["best_epoch"], out / "training_time.png")
    print(f"\nWrote {out / 'training_time.png'}")


if __name__ == "__main__":
    main()
