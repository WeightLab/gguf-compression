"""gpu_restore_table against hand-computed medians and ratios."""

import json

import gpu_restore_table as t


def write(d, name, decode, other):
    (d / name).write_text(
        json.dumps(
            {
                "per_kernel_s": {decode[0]: decode[1], "repack2_f16": other},
                "kernel_s": decode[1] + other,
                "bytes": 2_000_000_000,
                "wall_s": 5.0,
            }
        )
    )


def test_medians_and_ratios(tmp_path):
    for r, (a, b) in enumerate([(4.0, 2.0), (100.0, 3.0), (6.0, 1.0)], 1):
        write(tmp_path, f"x_B256_v3_r{r}.json", ("decode3", a), 1.0)
        write(tmp_path, f"x_B256_v5_r{r}.json", ("decode7_64", b), 1.0)
    rows = t.load(tmp_path)
    line = t.table(rows)[1].split(" | ")
    assert line[:5] == ["x", "256", "6.0000", "2.0000", "0.333"]  # median 6 of 4, 100, 6; 2 of 2, 3, 1
    assert line[5:8] == ["7.0000", "3.0000", "0.429"]
    assert line[8] == "0.667"  # 2 GB / 3 s
    assert line[9] == "decode7_64"
    assert line[10:] == ["5.00", "5.00", "3,3"]
