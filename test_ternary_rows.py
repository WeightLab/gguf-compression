"""ternary_rows.measure on matrices built by hand: uneven rows lower the per-row entropy, not the per-tensor one."""

import numpy as np

import ternary_rows as tr


def test_uneven_rows():
    q = np.array([[1, 1, 1, 1], [0, 2, 0, 2]], np.uint8)  # a row of zeros, a row of -1/+1
    r = tr.measure(q)
    assert r["zeros"] == 0.5
    assert abs(r["h_tensor_bits"] - 8 * 1.5) < 1e-9  # p = 1/4, 1/2, 1/4
    assert abs(r["h_per_row_bits"] - (0 + 4 * 1.0)) < 1e-9
    assert r["rows_all_zero"] == 1 and r["cols_all_zero"] == 0
    assert abs(r["h_per_col_bits"] - 8 * 1.0) < 1e-9  # each column: one zero, one of -1/+1: 1 bit per trit


def test_entropy_rows():
    c = np.array([[2, 2, 0], [0, 4, 0]])
    assert abs(tr.entropy_rows(c) - 4.0) < 1e-12
