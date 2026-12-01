"""Evaluation metrics: detection confusion matrix and image-level (alarm) metrics."""

import numpy as np
import pandas as pd

LABELS = ["smoke", "fire", "background"]


def detection_confusion(matrix_pred_true):
    """Ultralytics stores the confusion matrix as [predicted, true].

    Return it transposed as a table with rows = true class and columns = predicted class:
    true smoke/fire predicted as background = missed object; true background predicted as
    smoke/fire = false alarm.
    """
    m = np.asarray(matrix_pred_true).T.astype(int)
    return pd.DataFrame(m, index=[f"true_{x}" for x in LABELS],
                        columns=[f"pred_{x}" for x in LABELS])


def _safe_div(a, b):
    return a / b if b else 0.0


def per_class_from_confusion(cm):
    """TP, FP, FN, precision, recall and F1 for smoke and fire, read off the confusion matrix."""
    m = cm.to_numpy()
    rows = []
    for k, name in enumerate(LABELS[:2]):
        tp = int(m[k, k])
        fn = int(m[k].sum() - tp)      # missed, or given the wrong class
        fp = int(m[:, k].sum() - tp)   # false alarm, or the other class predicted as this one
        p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        rows.append(dict(cls=name, TP=tp, FP=fp, FN=fn, precision=p, recall=r,
                         f1=_safe_div(2 * p * r, p + r)))
    return pd.DataFrame(rows).set_index("cls")


def image_level_metrics(df):
    """Score each image as a yes/no decision, the way an alarm system uses the model.

    `df` needs boolean columns gt_smoke, gt_fire, pred_smoke, pred_fire (one row per image).
    Returns one row per task: smoke present, fire present, and any (the alarm).
    """
    df = df.astype({c: bool for c in ["gt_smoke", "gt_fire", "pred_smoke", "pred_fire"]})
    df = df.assign(gt_any=df.gt_smoke | df.gt_fire, pred_any=df.pred_smoke | df.pred_fire)
    rows = []
    for task in ("smoke", "fire", "any"):
        y, yhat = df[f"gt_{task}"], df[f"pred_{task}"]
        tp, tn = int((y & yhat).sum()), int((~y & ~yhat).sum())
        fp, fn = int((~y & yhat).sum()), int((y & ~yhat).sum())
        p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
        rows.append(dict(task=task, images=len(df), TP=tp, FP=fp, FN=fn, TN=tn,
                         accuracy=_safe_div(tp + tn, len(df)), precision=p, recall=r,
                         f1=_safe_div(2 * p * r, p + r),
                         false_alarm_rate=_safe_div(fp, fp + tn),
                         miss_rate=_safe_div(fn, fn + tp)))
    return pd.DataFrame(rows).set_index("task")
