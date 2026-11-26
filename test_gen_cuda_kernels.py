"""The kernels in the llama.cpp patch are gpu_kernels.SRC as gen_cuda_kernels.py writes them."""

import pathlib

import pytest

import gen_cuda_kernels as g

# gpu_kernels.SRC since 2026-11-26 (02c47e3d) guards its ulong typedef for hiprtc (gpu_decode.py on AMD); llama.cpp
# compiles the include with nvcc or hipcc, where __HIPCC_RTC__ is not defined, so the patches keep the plain typedef
HIPRTC_GUARD = (
    "#if defined(__HIPCC_RTC__)\n"
    "// hiprtc already defines ulong as unsigned long (64 bits on Linux, as here); redefining it is an error (MI300X, 2026-11-26)\n"
    "#else\n"
    "typedef unsigned long long ulong;\n"
    "#endif\n"
)


def repo_text_for_llamacpp():
    t = g.text()
    assert t.count(HIPRTC_GUARD) == 1
    return t.replace(HIPRTC_GUARD, "typedef unsigned long long ulong;\n")


def patched_file(name, patch="gqz_stream.patch"):
    lines, on = [], False
    for x in (
        pathlib.Path(__file__)
        .with_name("llamacpp_gqz")
        .joinpath(patch)
        .read_text()
        .splitlines()
    ):
        if x.startswith("diff --git"):
            on = x.endswith(name)
        elif on and x.startswith("+") and not x.startswith("+++"):
            lines.append(x[1:])
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("patch", ["gqz_stream.patch", "gqz_stream_v1.patch"])
def test_kernels_in_the_patch_are_the_repo_kernels(patch):
    assert patched_file("gqz-kernels.inc", patch) == repo_text_for_llamacpp()


def test_host_constants_match():
    src = patched_file("gqz-decode.cu")
    import gpu_decode
    import gpu_kernels

    assert f"LUT_BITS_HOST = {gpu_kernels.LUT_BITS};" in src
    assert "STREAM_PAD = 16 + 4 * 34;" in src and gpu_decode.STREAM_PAD == 16 + 4 * 34
    assert f"SHORT_CODES = {gpu_decode.SHORT_CODES};" in src
