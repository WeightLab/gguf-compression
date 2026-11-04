"""The kernels in the llama.cpp patch are gpu_kernels.SRC as gen_cuda_kernels.py writes them."""

import pathlib

import gen_cuda_kernels as g


def patched_file(name):
    lines, on = [], False
    for x in pathlib.Path(__file__).with_name("llamacpp_gqz").joinpath("gqz_stream.patch").read_text().splitlines():
        if x.startswith("diff --git"):
            on = x.endswith(name)
        elif on and x.startswith("+") and not x.startswith("+++"):
            lines.append(x[1:])
    return "\n".join(lines) + "\n"


def test_kernels_in_the_patch_are_the_repo_kernels():
    assert patched_file("gqz-kernels.inc") == g.text()


def test_host_constants_match():
    src = patched_file("gqz-decode.cu")
    import gpu_decode
    import gpu_kernels

    assert f"LUT_BITS_HOST = {gpu_kernels.LUT_BITS};" in src
    assert "STREAM_PAD = 16 + 4 * 34;" in src and gpu_decode.STREAM_PAD == 16 + 4 * 34
    assert f"SHORT_CODES = {gpu_decode.SHORT_CODES};" in src
