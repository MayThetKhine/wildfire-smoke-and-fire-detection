"""Step 8: is the difference real? Confidence intervals, a paired test and alarm operating curves.

Needs no GPU: it reads the per-image predictions that evaluate.py saved.

    python analysis.py --out results/analysis \
        --preds yolov8n=results/yolov8n/image_level_predictions_test.csv \
                yolo26n=results/yolo26n/image_level_predictions_test.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from wildfire.stats import alarm_frame, operating_curve, paired_test, rates_with_ci, threshold_for_false_alarm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", nargs="+", required=True, help="name=image_level_predictions_test.csv (2 models for the paired test)")
    ap.add_argument("--targets", nargs="+", type=float, default=[0.01, 0.02], help="false-alarm rates to find thresholds for")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = {k: alarm_frame(pd.read_csv(v)) for k, v in (p.split("=", 1) for p in args.preds)}

    ci = pd.DataFrame({k: rates_with_ci(af) for k, af in frames.items()}).T
    ci.to_csv(out / "rates_with_ci.csv")
    print("Alarm rates with 95% Wilson confidence intervals\n" + ci.round(4).to_string())

    names = list(frames)
    if len(names) >= 2:
        t = paired_test(frames[names[0]], frames[names[1]])
        pd.Series(t).to_csv(out / "mcnemar.csv")
        print(f"\nMcNemar ({names[0]} vs {names[1]}, same {t['images']} images): "
              f"{t['a_right_b_wrong']} only {names[0]} right, {t['b_right_a_wrong']} only {names[1]} right, "
              f"p = {t['p_value']:.4f}" + ("  -> significant at 0.05" if t["p_value"] < 0.05 else "  -> not significant at 0.05"))

    rows = []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name, af in frames.items():
        curve = operating_curve(af)
        curve.to_csv(out / f"operating_curve_{name}.csv", index=False)
        ax.plot(100 * curve.false_alarm, 100 * curve.caught, lw=2, label=name)
        for target in args.targets:
            hit = threshold_for_false_alarm(curve, target)
            if hit:
                rows.append(dict(model=name, max_false_alarm=target, **hit))
    ax.set_xlabel("False-alarm rate (%)")
    ax.set_ylabel("Smoke/fire images caught (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "operating_curve.png", dpi=200)
    plt.close(fig)

    if rows:
        op = pd.DataFrame(rows)
        op.to_csv(out / "operating_points.csv", index=False)
        print("\nThreshold needed for a given false-alarm rate\n" + op.round(3).to_string(index=False))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
