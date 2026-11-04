# First run of ternary_dot (2026-11-04, commit 79b22d1)

Kept as run. `run_passes` did not exist yet: threads were created anew for every pass, a cost that weighs on the 4-thread
times of the small tensors, and the desktop started with load 2.63. Its 1-thread ratios differ from the second run's too:
`mask_avx2_lut / tq2_ggml` 3.68-5.70 here, 6.68-7.29 there. `RESULTS.md` section 28 uses the second run.
