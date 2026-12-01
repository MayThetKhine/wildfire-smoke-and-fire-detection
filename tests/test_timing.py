"""Tests for the training-time log, including the fake "epoch 51/50" row bug."""

from types import SimpleNamespace

import pandas as pd

from wildfire.timing import EpochTimer, load_time_log, summarize


def test_end_without_start_writes_nothing(tmp_path):
    """Ultralytics fires the epoch-end callback once more during the final validation.
    With no epoch started, nothing may be logged."""
    timer = EpochTimer(tmp_path / "log.csv")
    timer.on_epoch_end(SimpleNamespace(epoch=49, epochs=50))
    assert not (tmp_path / "log.csv").exists()


def test_one_epoch_is_logged_once(tmp_path):
    timer = EpochTimer(tmp_path / "log.csv")
    trainer = SimpleNamespace(epoch=0, epochs=50)
    timer.on_epoch_start(trainer)
    timer.on_epoch_end(trainer)
    timer.on_epoch_end(trainer)                     # second call (final validation) is ignored
    log = pd.read_csv(tmp_path / "log.csv")
    assert list(log.epoch) == [1]


def write_run(tmp_path, n_epochs, extra_log_rows=0):
    results = pd.DataFrame({
        "epoch": range(1, n_epochs + 1),
        "metrics/mAP50(B)": [0.5 + 0.01 * i for i in range(n_epochs)],
        "metrics/mAP50-95(B)": [0.2 + 0.01 * min(i, 6) for i in range(n_epochs)],  # best at epoch 7
    })
    results.to_csv(tmp_path / "results.csv", index=False)
    log = pd.DataFrame({
        "epoch": range(1, n_epochs + 1 + extra_log_rows),
        "epoch_seconds": 240.0,
        "gpu_mem_GB": 3.2,                           # older capitalised column names
        "ram_GB": 5.5,
        "timestamp": "x",
    })
    log.to_csv(tmp_path / "log.csv", index=False)


def test_summary_drops_extra_rows_and_reads_old_columns(tmp_path):
    write_run(tmp_path, n_epochs=10, extra_log_rows=1)  # the fake epoch 11 row
    s = summarize(tmp_path / "log.csv", tmp_path / "results.csv", epochs_planned=50, train_images=14101)
    assert s["epochs_run"] == 10
    assert s["early_stopped"] is True
    assert s["total_hours"] == round(10 * 240 / 3600, 2)
    assert s["best_epoch"] == 7
    assert s["hours_to_best_epoch"] == round(7 * 240 / 3600, 2)
    assert s["peak_gpu_mem_gb"] == 3.2


def test_load_time_log_keeps_last_duplicate(tmp_path):
    pd.DataFrame({"epoch": [1, 1, 2], "epoch_seconds": [100, 200, 300]}).to_csv(tmp_path / "l.csv", index=False)
    tl = load_time_log(tmp_path / "l.csv")
    assert list(tl.epoch_seconds) == [200, 300]
