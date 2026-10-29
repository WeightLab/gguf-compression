# Format-aware zstd baseline (2026-10-29, RESULTS.md section 11)

Predictions: `PREDICTIONS.md` (Z-P1 to Z-P5 commit 779e29c; Z3 2987ce5; hypothesis L 423128d), each before its run.
The logs say "+ uncommitted <script>": the scripts were committed with these results.

| file | what |
|---|---|
| `STEM.log`, `STEM.json` | Z1 and Z2 (`zstd_fields.py`): conditions, command, every stream's input and output bytes, totals |
| `STEM_ranges.log`, `STEM_ranges.json` | Z3 (`zstd_ranges.py`) |
| `STEM_chunk_entropy.txt` | hypothesis L (`chunk_entropy.py`): per-tensor against per-chunk entropy of q |
| `table.txt` | `zstd_table.py`: every variant next to the containers |
| `zstd_vs_container.txt` | `zstd_vs_container.py`: Z1 against the container without its indexes |
| `mutants.txt` | 5 mutants of the two zstd scripts, all caught by their tests |

zstd's memory is not in the logs (`/usr/bin/time` measured the Python process only).
