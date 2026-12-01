"""Training-time monitoring: per-epoch log written by Ultralytics callbacks, and a summary."""

import csv
import time
from pathlib import Path

import pandas as pd


class EpochTimer:
    """Logs each epoch's duration (training + validation), peak GPU memory and RAM to a CSV.

    The log is appended to, so it keeps the full history when Colab disconnects and
    training resumes.
    """

    FIELDS = ["epoch", "epoch_seconds", "gpu_mem_gb", "ram_gb", "timestamp"]

    def __init__(self, log_csv):
        self.log_csv = Path(log_csv)
        self._start = None

    def attach(self, model):
        model.add_callback("on_train_epoch_start", self.on_epoch_start)
        model.add_callback("on_fit_epoch_end", self.on_epoch_end)
        return model

    def on_epoch_start(self, trainer):
        self._start = time.time()
        torch = _torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_epoch_end(self, trainer):
        # Ultralytics also fires this callback during the final validation of best.pt,
        # with no epoch started. Skipping it avoids a fake "epoch 51/50" row.
        if self._start is None:
            return
        seconds, self._start = time.time() - self._start, None
        torch = _torch()
        gpu = torch.cuda.max_memory_reserved() / 1e9 if torch is not None and torch.cuda.is_available() else 0.0
        self.write_row(trainer.epoch + 1, seconds, gpu, _ram_gb())
        left = trainer.epochs - (trainer.epoch + 1)
        print(f"[time] epoch {trainer.epoch + 1}/{trainer.epochs}: {seconds / 60:.1f} min, "
              f"GPU {gpu:.1f} GB, est. remaining if no early stop {left * seconds / 3600:.2f} h")

    def write_row(self, epoch, seconds, gpu_gb, ram_gb):
        new = not self.log_csv.exists()
        self.log_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.log_csv.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.FIELDS)
            w.writerow([epoch, round(seconds, 1), round(gpu_gb, 2), round(ram_gb, 2),
                        time.strftime("%Y-%m-%d %H:%M:%S")])


def summarize(log_csv, results_csv, epochs_planned, train_images):
    """Total and per-epoch time, time to the best epoch, and peak memory."""
    res = pd.read_csv(results_csv)
    res.columns = res.columns.str.strip()
    tl = load_time_log(log_csv)
    tl = tl[tl.epoch <= res.epoch.max()]  # keep only real epochs
    best_epoch = int(res.loc[res["metrics/mAP50-95(B)"].idxmax(), "epoch"])
    return dict(
        epochs_run=len(tl),
        early_stopped=len(tl) < epochs_planned,
        total_hours=round(tl.epoch_seconds.sum() / 3600, 2),
        mean_epoch_min=round(tl.epoch_seconds.mean() / 60, 2),
        min_epoch_min=round(tl.epoch_seconds.min() / 60, 2),
        max_epoch_min=round(tl.epoch_seconds.max() / 60, 2),
        best_epoch=best_epoch,
        hours_to_best_epoch=round(tl[tl.epoch <= best_epoch].epoch_seconds.sum() / 3600, 2),
        peak_gpu_mem_gb=float(tl.gpu_mem_gb.max()),
        peak_ram_gb=float(tl.ram_gb.max()),
        images_per_sec=round(train_images / tl.epoch_seconds.mean(), 1),  # includes validation time
    )


def load_time_log(log_csv):
    """Read the per-epoch log; column names are lower-cased so older logs (gpu_mem_GB) also work."""
    tl = pd.read_csv(log_csv)
    tl.columns = tl.columns.str.strip().str.lower()
    return tl.drop_duplicates("epoch", keep="last").sort_values("epoch")


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().used / 1e9
    except ImportError:
        return 0.0
