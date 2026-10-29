# Q8_0 container runs (2026-10-28)

Code: `gguf_pack.py`, `run_container.sh`, `container_compare.py`; predictions C1-C7 in `PREDICTIONS.md`
(commit 465fdfe, before the code). The run logs say "commit 465fdfe": the three scripts were not yet
in git (untracked, so the script's check did not flag them; fixed after the run) and are committed
with these results.

| file | what |
|---|---|
| `run_B64.log`, `run_B256.log` | conditions, commands, time and peak RSS, SHA-256 of original and restored, `cmp` |
| `pack_Q8_0_B*.json` | per tensor and total bytes of every part of the written file |
| `compare_Q8_0_B*.txt` | the written file against the size model (`container_compare.py`) |
| `mutants.txt` | `mutants_gguf_pack.py`: 7 mutants of the container code, all caught by `test_gguf_pack.py` |
| `run_B256_failed_u8_block_field.log` | first B = 256 run: failed before writing anything, B was stored in one byte (max 255) |
| `*_B64_superseded_u8_format.*` | first B = 64 run with that one-byte field (1,246,313,914 bytes, restored identical); superseded by the u16 field, one byte larger |

The packed and restored files are in `models/packed/` (not in git); `run_container.sh` regenerates them.

After the runs the scripts were formatted with ruff (line length 120) and two lint findings fixed (import
order; an unused variable renamed): no change of behaviour. The 14 tests and the 7 mutants were run again
on the committed code and pass / are caught; `container_compare.py` gives the same output.

## GQZ2, every format (2026-10-29, RESULTS.md section 10)

Predictions D1-D7: `PREDICTIONS.md`, commit ef69d56, before the code. The run logs say "commit ef69d56 +
uncommitted gguf_pack.py": the generic code was committed with these results.

| file | what |
|---|---|
| `run_STEM_B*.log` | conditions, commands, time and peak RSS, SHA-256 of original and restored, `cmp` |
| `pack_STEM_B*.json` | bytes of every part of every tensor |
| `compare_STEM_B*.txt` | the written file against the size model (`container_compare.py`) |
| `table.txt` | all ten runs (`container_table.py`) |
| `mutants_gqz2.txt` | 10 mutants of the GQZ2 code, all caught by `test_gguf_pack.py` |
| `*_bitnet_b1_58-large-TQ2_0_B64_superseded_short_tail.*` | first TQ2_0 run: each stream's short last block (a tensor's last 5-trit groups) was in the index fields, so it set the shortest length and widened every field; 176,935,223 bytes (81.5061%), decoded identical. Fixed by leaving it out with its own u32 offset, as `kq_measure.py` counts it |
| `*_failed_disk_full.*` | Q6_K B = 256 (unpack) and Q8_0 B = 64 and 256 (pack) stopped with no space left: the restored copies of earlier runs filled the disk. They were deleted (each had matched the original's SHA-256 in its log) and the three runs repeated |

The restored copies are not kept on disk (each is the original file; its SHA-256 is in the log).
After the runs the scripts were formatted with ruff; the 32 tests and 10 mutants were run again and the
comparisons reproduce byte for byte.
