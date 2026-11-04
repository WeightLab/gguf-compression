First run of round 4 (2026-11-04, commit 72cc8f5). The bench failed at once: run_v7.sh, made from run_v6.sh, lacked
the line that copies the 1B containers to the desktop's /tmp, which had been emptied ("No such file or directory",
bench4.out; the log records "bench exit 1"). Tests (350 passed) and mutants ran: 43 of 46 caught; the survivor
"decode6: staged words used one past those copied" showed that no test made a chunk need more stream words than
decode6 copies. Fixed: test_stream_of_long_codes (blocks of 20-bit codes; the mutant fails it on pocl), and the
copy line restored. Rerun in the parent directory.
