import pandas as pd
import pytest

from wildfire.stats import alarm_frame, mcnemar_exact, operating_curve, paired_test, wilson_ci


def test_wilson_contains_rate_and_stays_in_0_1():
    lo, hi = wilson_ci(2203, 2301)
    assert lo < 2203 / 2301 < hi and 0 <= lo and hi <= 1
    assert wilson_ci(0, 10)[0] == 0.0


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2 ** 10)


def _df(conf, gt):
    return pd.DataFrame(dict(image=[f"{i}.jpg" for i in range(len(gt))], gt_smoke=gt, gt_fire=[False] * len(gt),
                             pred_smoke=[c >= 0.25 for c in conf], pred_fire=[False] * len(gt), max_conf=conf))


def test_operating_curve_monotone():
    af = alarm_frame(_df([0.9, 0.6, 0.3, 0.0, 0.5], [True, True, True, False, False]))
    c = operating_curve(af)
    assert c.caught.is_monotonic_decreasing and c.false_alarm.is_monotonic_decreasing
    assert c.iloc[0].caught == 1.0 and c.iloc[0].false_alarm == 0.5


def test_paired_test_counts_disagreements():
    gt = [True, True, False]
    a = alarm_frame(_df([0.9, 0.9, 0.0], gt))   # all right
    b = alarm_frame(_df([0.9, 0.0, 0.9], gt))   # wrong on 2
    t = paired_test(a, b)
    assert (t["a_right_b_wrong"], t["b_right_a_wrong"]) == (2, 0)
