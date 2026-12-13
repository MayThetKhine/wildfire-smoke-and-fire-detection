"""Charts for the report: confusion matrices, training curves and training time."""

import matplotlib

matplotlib.use("Agg")  # save to files; works without a screen
import matplotlib.pyplot as plt
import numpy as np


def confusion_matrix_png(cm, path, normalize=False):
    """Detection confusion matrix (rows = true, columns = predicted).

    normalize=True divides the smoke and fire rows by their totals, so the diagonal is recall.
    """
    m = cm.to_numpy().astype(float)
    rows = [r.replace("true_", "") for r in cm.index]
    cols = [c.replace("pred_", "") for c in cm.columns]
    if normalize:
        m, rows = m[:2] / np.maximum(m[:2].sum(axis=1, keepdims=True), 1), rows[:2]
    fig, ax = plt.subplots(figsize=(6, 4 if normalize else 5))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized by true class" if normalize else "Counts")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            text = f"{m[i, j]:.2f}" if normalize else f"{int(m[i, j])}"
            dark = m[i, j] > (0.6 if normalize else m.max() * 0.6)
            ax.text(j, i, text, ha="center", va="center", color="white" if dark else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def image_level_png(metrics, path):
    """Three 2x2 matrices: smoke present, fire present, any alarm."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, task in zip(axes, ["smoke", "fire", "any"]):
        r = metrics.loc[task]
        m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        names = ["no alarm", "alarm"] if task == "any" else [f"no {task}", task]
        ax.imshow(m, cmap="Oranges")
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Image level: {task}")
        for i in range(2):
            for j in range(2):
                share = m[i, j] / max(m[i].sum(), 1)
                ax.text(j, i, f"{m[i, j]}\n({share:.1%})", ha="center", va="center",
                        color="white" if m[i, j] > m.max() * 0.6 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_time_png(time_log, results, best_epoch, path):
    """Minutes per epoch, and validation mAP50 against cumulative training hours."""
    res = results.set_index("epoch")
    tl = time_log[time_log.epoch.isin(res.index)]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].bar(tl.epoch, tl.epoch_seconds / 60)
    ax[0].axhline(tl.epoch_seconds.mean() / 60, color="k", ls="--", lw=1, label="mean")
    ax[0].set(xlabel="epoch", ylabel="minutes", title="Time per epoch (train + val)")
    ax[0].legend()
    hours = tl.epoch_seconds.cumsum() / 3600
    ax[1].plot(hours, res.loc[tl.epoch, "metrics/mAP50(B)"].values, marker="o", ms=3)
    ax[1].axvline(hours[tl.epoch <= best_epoch].max(), color="r", ls="--", lw=1,
                  label=f"best epoch {best_epoch}")
    ax[1].set(xlabel="cumulative training time (hours)", ylabel="val mAP50",
              title="Accuracy vs training time")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_png(table, path):
    """Side-by-side bars for the metrics that matter for an alarm: caught, false alarms, mAP."""
    cols = [c for c in ["fires_caught", "false_alarm_rate", "mAP50", "night_fires_caught"] if c in table]
    labels = {"fires_caught": "Fires caught (recall)", "false_alarm_rate": "False alarm rate",
              "mAP50": "mAP@0.5", "night_fires_caught": "Night: fires caught"}
    fig, ax = plt.subplots(figsize=(1.8 * len(cols) + 2, 4))
    width = 0.8 / len(table)
    x = np.arange(len(cols))
    for k, (name, row) in enumerate(table.iterrows()):
        bars = ax.bar(x + k * width, [row[c] for c in cols], width, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x + width * (len(table) - 1) / 2, [labels[c] for c in cols])
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
