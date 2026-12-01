"""Step 2: train a YOLO detector. Resumes automatically if the run was interrupted.

    python train.py --data outputs/data.yaml --project /content/drive/MyDrive/wildfire_project/runs
    python train.py --data outputs/data.yaml --subset 2000 --epochs 5 --name pilot   # quick pilot
"""

import argparse
from pathlib import Path

import yaml

from wildfire.data import random_subset, write_data_yaml
from wildfire.timing import EpochTimer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml written by check_data.py")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt, yolov8s.pt, yolov8m.pt, rtdetr-l.pt ...")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15, help="stop if validation does not improve for this many epochs")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", type=int, default=0,
                    help="train on a seeded random sample of N images (never use Ultralytics' fraction)")
    ap.add_argument("--project", default="runs", help="output folder; put it on Google Drive in Colab")
    ap.add_argument("--name", default=None, help="run name (default: full_<model>)")
    args = ap.parse_args()

    from ultralytics import YOLO  # heavy import, only needed here

    name = args.name or "full_" + Path(args.model).stem
    run_dir = Path(args.project) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    last, done = run_dir / "weights" / "last.pt", run_dir / "TRAINING_DONE"
    timer = EpochTimer(run_dir / "training_time_log.csv")

    if done.exists():
        print(f"{name} already finished. Delete {done} to train again.")
        return

    if last.exists():
        print(f"Resuming {name} from {last}")
        timer.attach(YOLO(str(last))).train(resume=True)
    else:
        data = args.data
        if args.subset:
            root = yaml.safe_load(Path(args.data).read_text())["path"]
            subset_txt = run_dir / "train_subset.txt"
            random_subset(root, args.subset, args.seed, subset_txt)
            data = write_data_yaml(root, run_dir / "data_subset.yaml", train=subset_txt)
            print(f"Training on a random {args.subset}-image subset (seed {args.seed})")

        train_args = dict(data=str(data), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                          batch=args.batch, workers=args.workers, seed=args.seed, cache=False, amp=True,
                          project=str(args.project), name=name, exist_ok=True, plots=True)
        try:
            timer.attach(YOLO(args.model)).train(**train_args)
        except RuntimeError as err:  # torch.cuda.OutOfMemoryError is a RuntimeError
            if "out of memory" not in str(err).lower() or args.batch <= 8:
                raise
            print("GPU out of memory, retrying with batch=8")
            _free_gpu()
            timer.attach(YOLO(args.model)).train(**{**train_args, "batch": 8})

    done.write_text("training finished\n")
    print(f"Best weights: {run_dir / 'weights' / 'best.pt'}")


def _free_gpu():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
