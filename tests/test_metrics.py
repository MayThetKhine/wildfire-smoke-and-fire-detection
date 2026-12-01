"""Tests for the confusion-matrix and image-level metrics, with hand-checked numbers."""

import numpy as np
import pandas as pd
import pytest

from wildfire.metrics import detection_confusion, image_level_metrics, per_class_from_confusion

# Ultralytics layout: rows = predicted, columns = true (smoke, fire, background)
ULTRA = np.array([
    [800, 30, 200],    # predicted smoke
    [20, 1100, 300],   # predicted fire
    [931, 1036, 0],    # predicted background (= missed)
])


def test_confusion_is_transposed_to_true_by_predicted():
    cm = detection_confusion(ULTRA)
    assert cm.loc["true_smoke", "pred_background"] == 931   # missed smoke
    assert cm.loc["true_background", "pred_fire"] == 300    # false fire alarm
    assert cm.loc["true_fire", "pred_smoke"] == 30          # fire called smoke


def test_per_class_from_confusion_by_hand():
    pc = per_class_from_confusion(detection_confusion(ULTRA))
    smoke = pc.loc["smoke"]
    assert (smoke.TP, smoke.FP, smoke.FN) == (800, 230, 951)
    assert smoke.precision == pytest.approx(800 / 1030)
    assert smoke.recall == pytest.approx(800 / 1751)
    fire = pc.loc["fire"]
    assert (fire.TP, fire.FP, fire.FN) == (1100, 320, 1066)


def per_image(rows):
    return pd.DataFrame(rows, columns=["gt_smoke", "gt_fire", "pred_smoke", "pred_fire"])


def test_image_level_alarm_counts():
    df = per_image([
        (True, False, True, False),    # smoke found            -> TP
        (False, True, True, False),    # fire called smoke      -> alarm still raised (TP for "any")
        (True, True, False, False),    # missed both            -> FN
        (False, False, False, True),   # background, fire alarm -> FP
        (False, False, False, False),  # background, quiet      -> TN
    ])
    m = image_level_metrics(df)
    alarm = m.loc["any"]
    assert (alarm.TP, alarm.FN, alarm.FP, alarm.TN) == (2, 1, 1, 1)
    assert alarm.miss_rate == pytest.approx(1 / 3)
    assert alarm.false_alarm_rate == pytest.approx(1 / 2)
    assert m.loc["fire", "TP"] == 0          # the fire image was labelled smoke
    assert m.loc["smoke", "TP"] == 1


def test_image_level_no_division_by_zero():
    m = image_level_metrics(per_image([(False, False, False, False)]))
    assert m.loc["any", "precision"] == 0.0
    assert m.loc["any", "miss_rate"] == 0.0
    assert m.loc["any", "accuracy"] == 1.0
