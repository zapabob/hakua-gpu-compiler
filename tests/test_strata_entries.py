"""Check the Strata bridge without requiring a private engine checkout."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.strata_entries import inline, unique, update

MODULE = """.visible .entry k(.param .u64 arg0, .param .b32 arg1)
{
.reg .b32 %r<512>;
.reg .b64 %d<512>;
ld.param.u64 %d0, [arg0];
ld.param.b32 %r1, [arg1];
mov.u32 %r2, %tid.x;
ret;
}
"""


def test_registers_do_not_shadow_nvcc_inputs() -> None:
    body = inline("k", "lr", "float* p, int n", MODULE)
    assert "mov.b32 %%gpucc_r1, %1;" in body
    assert "mov.u32 %%gpucc_r2, %%tid.x;" in body
    assert '"l"(p), "r"(n)' in body


def test_reject_drift() -> None:
    with pytest.raises(ValueError):
        inline("k", "lr", "int p, int n", MODULE)
    with pytest.raises(ValueError):
        inline("k", "lr", "int* p, int n", MODULE.replace("[arg1]", "[arg2]"))
    with pytest.raises(ValueError):
        unique("abc", "abc abc")


def test_unchanged_output_retains_timestamp(tmp_path: Path) -> None:
    output = tmp_path / "host.cu"
    update(output, "unchanged")
    stamp = output.stat().st_mtime_ns
    update(output, "unchanged")
    assert stamp == output.stat().st_mtime_ns
    update(output, "updated")
    assert output.read_text() == "updated"

@pytest.mark.skipif("GPUCC_TEST_COMPILER" not in os.environ, reason="needs gpucc")
def test_kernel_edit_isolated_from_host(tmp_path: Path) -> None:
    src = tmp_path / "sample.hip.cpp"
    host = tmp_path / "hy4.cu"
    header = host.with_suffix(".cuh")
    kernel = host.with_suffix(".kernels.cu")
    script = Path(__file__).resolve().parents[1] / "scripts/strata_entries.py"
    command = [
        sys.executable, str(script), "hy4", os.environ["GPUCC_TEST_COMPILER"],
        str(src), str(host), "--include", str(tmp_path),
    ]
    unit = """namespace hy4 {}
using namespace hy4;
__global__ void k_hy4_arch_probe(int* p) {
    if (p) *p = 1;
}
__global__ void k_dfly_logp_top64(float* a, int n, int* b, int* c, int* d) {
    b[0] = n;
}
void host_only() {}
"""
    src.write_text(unit)
    subprocess.run(command, check=True)
    stamp = host.stat().st_mtime_ns, header.stat().st_mtime_ns
    original = kernel.read_bytes()
    src.write_text(unit.replace("*p = 1", "*p = 2"))
    subprocess.run(command, check=True)
    assert stamp == (host.stat().st_mtime_ns, header.stat().st_mtime_ns)
    assert original != kernel.read_bytes()
    assert "host_only" in host.read_text()
    assert "host_only" not in kernel.read_text()
