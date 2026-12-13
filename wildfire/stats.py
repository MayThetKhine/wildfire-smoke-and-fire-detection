"""Statistics for the alarm metrics: confidence intervals, a paired test and the operating curve."""

from math import comb, sqrt

import numpy as np
import pandas as pd


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n (better than +/- for rates near 0 or 1)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test.

    b = images model A got right and model B got wrong, c = the reverse. Only these
    disagreements carry information about which model is better on the same images.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def alarm_frame(df):
    """Per-image truth and alarm columns from an image_level_predictions CSV."""
    gt = df.gt_smoke.astype(bool) | df.gt_fire.astype(bool)
    alarm = df.pred_smoke.astype(bool) | df.pred_fire.astype(bool)
    return pd.DataFrame(dict(image=df.image, truth=gt, alarm=alarm, conf=df.max_conf.astype(float)))


def rates_with_ci(af):
    tp = int((af.truth & af.alarm).sum())
    fn = int((af.truth & ~af.alarm).sum())
    fp = int((~af.truth & af.alarm).sum())
    tn = int((~af.truth & ~af.alarm).sum())
    caught, fa = tp / max(tp + fn, 1), fp / max(fp + tn, 1)
    return dict(caught=caught, caught_lo=wilson_ci(tp, tp + fn)[0], caught_hi=wilson_ci(tp, tp + fn)[1],
                false_alarm=fa, fa_lo=wilson_ci(fp, fp + tn)[0], fa_hi=wilson_ci(fp, fp + tn)[1],
                TP=tp, FN=fn, FP=fp, TN=tn)


def paired_test(af_a, af_b):
    """McNemar test on whether each image was handled correctly (alarm == truth) by A and B."""
    m = af_a.merge(af_b, on="image", suffixes=("_a", "_b"))
    ok_a, ok_b = m.alarm_a == m.truth_a, m.alarm_b == m.truth_b
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    return dict(images=len(m), a_right_b_wrong=b, b_right_a_wrong=c, p_value=mcnemar_exact(b, c))


def operating_curve(af, thresholds=None):
    """Fires caught and false-alarm rate as the alarm threshold on max box confidence changes.

    Only thresholds at or above the evaluation confidence (0.25) are meaningful, because
    boxes below it were never kept.
    """
    thresholds = np.round(np.arange(0.25, 0.951, 0.01), 2) if thresholds is None else thresholds
    rows = []
    pos, neg = af.truth.sum(), (~af.truth).sum()
    for t in thresholds:
        alarm = af.conf >= t
        rows.append(dict(threshold=float(t), caught=float((alarm & af.truth).sum() / max(pos, 1)),
                         false_alarm=float((alarm & ~af.truth).sum() / max(neg, 1))))
    return pd.DataFrame(rows)


def threshold_for_false_alarm(curve, target):
    """Lowest threshold whose false-alarm rate is at or below target, and the catch rate there."""
    ok = curve[curve.false_alarm <= target]
    return None if ok.empty else ok.iloc[0].to_dict()
