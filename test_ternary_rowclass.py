"""ternary_rowclass.tensor_bits on a matrix counted by hand: a row of zeros and a row of -1/+1."""

import numpy as np

import ternary_rowclass as rc

Q = np.array([[1, 1, 1, 1, 1], [0, 2, 0, 2, 0]], np.uint8)  # groups 121 and 60


def test_groups():
    assert rc.groups_of(Q).ravel().tolist() == [121, 60]
    assert rc.groups_of(Q[:, :4]).ravel().tolist() == [121, 1 * 81 + 60 - 0]  # padded with code 1 (zero)


def test_bits():
    assert rc.tensor_bits(Q, 1, False) == 2 + 1215  # two symbols, one bit each, one table
    assert rc.tensor_bits(Q, 1, True) == 2 + 1 + 1215  # two flags; the zero row removed; one symbol, one bit
    assert rc.tensor_bits(Q, 2, False) == 2 * 1 + 2 * 1215 + 2  # two classes of one row: ids of one bit per row
