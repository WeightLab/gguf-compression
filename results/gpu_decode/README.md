# GPU decoder runs (2026-10-29, RESULTS.md section 12)

Predictions G-P1 to G-P5: `PREDICTIONS.md`, commit e82cda7, before the code. The run log says "+ uncommitted
gpu_kernels.py/gpu_decode.py": committed with these results. The kernels and host were formatted with ruff
after the run (no change of behaviour); the 22 tests and 14 mutants were rerun on the committed code.

| file | what |
|---|---|
| `gtx1050ti_v2/`, `pocl_v2/` | the v1/v2 A/B sessions of RESULTS section 15 |
| `gtx1050ti/`, `hd500/` | the GPU sessions of RESULTS sections 13 and 14 (log, per-run JSON, pip freeze; GPU monitor on the GTX 1050 Ti, device details on the HD 500) |
| `run_pocl.log` | `./run_gpu_decode.sh pocl`: conditions, commands, kernel and wall time, peak RSS, SHA-256 of original and restored, for each of the ten containers, a timing pass and a `--check-cpu` pass |
| `pocl_STEM_B*_time.json`, `pocl_STEM_B*_check.json` | per tensor kernel time; the check pass has `equal_to_cpu` per tensor |
| `nvrtc_compile.txt` | `gpu_compile_check.py`: NVRTC 12.9 compiles for sm_61, sm_80, sm_90 |
| `nvrtc_compile_failed_no_device_annotation.txt` | the first compile, failed: helper functions without `__device__` |
| `mutants.txt` | `mutants_gpu.py`: 14 kernel mutants, all caught by `test_gpu_decode.py` |

pocl runs the OpenCL kernels on the CPU (Intel Core i5-3470T): these times are not GPU times.
