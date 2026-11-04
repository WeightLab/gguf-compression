# First GPU run, before the slice upload (2026-11-04)

Kept as run, with the patch of commit cfaee3d: a non-host buffer got one staging buffer the size of the tensor. Script:
`../run_gpu_stream.sh` differs from the one used here in three lines (container path, sha256 list, unpack status).

Q4_K_M did not run: the script's path `/mnt/f/gqz_ctl/` held no Q4_K_M container, so the restore produced an empty file
and all four loads exited 1. Q8_0 ran; its one-pass peak RSS missed prediction G2 (1.30x). See `RESULTS.md` section 26.
