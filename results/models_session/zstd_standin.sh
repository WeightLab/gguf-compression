#!/bin/sh
# Stand-in for the zstd command line on a box without it (no sudo): python-zstandard (libzstd 1.5.7),
# streaming, all cores, checksum on as the CLI writes it. Handles: --version, -LEVEL, -T0, -c, -q, [FILE].
exec ~/venv_gpu/bin/python -c '
import sys, zstandard as z
a = sys.argv[1:]
if "--version" in a:
    print("zstd stand-in: python-zstandard %s, libzstd %d.%d.%d, -T0 = all cores, checksum on" % ((z.__version__,) + z.ZSTD_VERSION)); sys.exit()
lvl = next(int(x[1:]) for x in a if x[1:].isdigit())
files = [x for x in a if not x.startswith("-")]
src = open(files[0], "rb") if files else sys.stdin.buffer
c = z.ZstdCompressor(level=lvl, threads=-1, write_checksum=True)
c.copy_stream(src, sys.stdout.buffer, read_size=1 << 20, write_size=1 << 20)
' "$@"
