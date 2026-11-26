# AM8, transcribed (weaker evidence than a data file)

`results/amd/run_am8.sh` ran on droplet 623607727 at 12:08-12:21 UTC with `gqz_stream_v1.patch` at commit 462df6fe (one
tile per block by default under `GGML_USE_HIP`). Its folder `/root/g/out_am8/` was in the watchdog's fetch list, but
SSH refused the connections of the final fetch and the droplet was destroyed without it. The lines below are exact
copies of `am8.log` lines that a monitoring loop printed during the run (SSH `grep` of the file); the jsonl, err and
check files are lost.

```
[2026-11-26T12:10:31Z] build: exit 0, 114 s
[2026-11-26T12:10:44Z] bf16_r1: exit 0, tg 137.944474
[2026-11-26T12:11:19Z] newdefault_r1: exit 0, tg 68.100969
[2026-11-26T12:11:52Z] B1216_r1: exit 0, tg 64.277645
[2026-11-26T12:12:24Z] B0_r1: exit 0, tg 68.785072
[2026-11-26T12:12:30Z] bf16_r2: exit 0, tg 136.832904
[2026-11-26T12:13:02Z] newdefault_r2: exit 0, tg 68.752380
[2026-11-26T12:13:34Z] B1216_r2: exit 0, tg 64.291127
[2026-11-26T12:14:06Z] B0_r2: exit 0, tg 68.733782
[2026-11-26T12:14:32Z] shape lines 253, with grid != tiles: 0
[2026-11-26T12:15:00Z] check new default (0.6b): 788 checks, 0 wrong
[2026-11-26T12:20:58Z] check new default (8b): 1012 checks, 0 wrong
[2026-11-26T12:20:58Z] AM8_DONE
```
