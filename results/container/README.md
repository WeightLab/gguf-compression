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
