"""clock_threshold_table.thresholds on synthetic trials: a gap that drops the clock and one that does not."""

from clock_threshold_table import thresholds


def trial(gap, before, ramp, r=0):
    return {"round": r, "gap_ms": gap, "slept_ms": gap + 0.05, "before_mhz": before, "ramp_ms_mhz": ramp}


def test_thresholds():
    T = [
        trial(0, 1700.0, [[0.2, 1690.0], [2.5, 1700.0]]),
        trial(2000, 1700.0, [[0.4, 600.0], [2.5, 1000.0], [4.6, 1620.0], [6.7, 1700.0]]),
        trial(2000, 1600.0, [[0.4, 800.0], [2.5, 1600.0]], r=1),
    ]
    out = thresholds(T)
    assert out[0]["first_over_before"] == 1690.0 / 1700.0
    assert out[0]["back_095_ms"] == [0.2]
    g = out[2000]
    assert g["rounds"] == 2
    assert g["first_over_before"] == (600.0 / 1700.0 + 800.0 / 1600.0) / 2
    assert g["ramp_min_mhz"] == 600.0
    assert g["back_095_ms"] == [4.6, 2.5]  # 1620 >= 0.95 * 1700 = 1615
