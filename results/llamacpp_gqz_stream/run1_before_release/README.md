First run of S1-S5 (2026-11-04, commit 73509d5, gqz_stream.patch before the page release), kept as run.
- S1 (10 of 10 restore with the original sha256) and S2 (logits identical in five formats) held.
- S3 failed: peak RSS of the one-pass run was 1.43x (Q4_K_M) and 1.57x (Q8_0) the .gguf's without mmap, about the
  section 21 path's. Cause: the container itself, read through a private mapping, stayed resident (every page touched
  counts in RSS until unmapped). Fixed by releasing each chunk's container pages after it is read (MADV_DONTNEED);
  measured again in the parent directory (PREDICTIONS S6, S7).
- S4's decode times here (5.1 s Q4_K_M, 9.7 s Q8_0; 11.3 s in the S2 run) are not usable: another job (the ternary
  row analysis of section 24) was running on the same 4 cores during part of this run. Repeated on an idle machine:
  3.8-3.9 s for both (the run in the parent directory waits for a load average under 0.5 before each step).
- The first line of run_stream.log names gqz.patch; the build was gqz_stream.patch (see ../conditions.txt).
