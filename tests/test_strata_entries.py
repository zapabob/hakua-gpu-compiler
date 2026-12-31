"""Check the Strata bridge without requiring a private engine checkout."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.strata_entries import (
    Entry, compile_entries, definition_params, direct_launches, inline, render,
    unique, update, validate_body,
)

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


def test_kernel_defaults() -> None:
    params = "float* p = nullptr, int n=0"
    assert definition_params(params) == "float* p, int n"
    assert '"l"(p), "r"(n)' in inline("k", "lr", definition_params(params), MODULE)
    with pytest.raises(ValueError, match="unsupported kernel default"):
        definition_params("float* p, int n=0+1")


def test_hip_only_fence_validation() -> None:
    fence = "#if defined(__HIPCC__)  // #697: HIP only\n    __threadfence_system();\n#endif"
    validate_body("ring", fence)
    for invalid in (fence.replace("__HIPCC__", "__CUDACC__"),
                    fence.replace("#endif", "#else\n    *seq=0;\n#endif"),
                    fence.replace("__threadfence_system();", "*seq=1;"),
                    fence.replace("HIP only", "HIP only\\")):
        with pytest.raises(ValueError, match="unsupported body"):
            validate_body("ring", invalid)


def test_registers_do_not_shadow_nvcc_inputs() -> None:
    body = inline("k", "lr", "float* p, int n", MODULE)
    assert "mov.b32 %%gpucc_r1, %1;" in body
    assert "mov.u32 %%gpucc_r2, %%tid.x;" in body
    assert '"l"(p), "r"(n)' in body


def test_hy4_driver_entries_keep_header_aliases(tmp_path: Path) -> None:
    entry = Entry("hy4_embed", tmp_path / "kernels.h", tmp_path / "hy4_embed.cu")
    header = entry.output.with_suffix(".cuh")
    aliases = "".join(f"using ::gpucc_hy4_embed::{name};\n" for name in entry.kernels())
    declarations = "".join(
        f"extern __global__ void {name}(const float* __restrict__ x, size_t n);\n"
        for name in entry.kernels()
    )
    products = {entry.output: aliases, entry.output.with_suffix(".ptx"): MODULE,
                header: "namespace gpucc_hy4_embed {\n" + declarations + "}\n"}
    direct_launches(entry, products)
    assert products[entry.output] == aliases
    assert "extern __global__" not in products[header]
    assert products[header].count("inline void gpu_launch(") == 1
    assert "HY4_DRY_LAUNCH" in products[header]
    for name in entry.kernels():
        assert f"DriverEntry<decltype(&invoke_{name})> {name}" in products[header]
        assert f'resolve("{name}")' in products[header]


def test_hy4_header_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    header = Entry("hy4_embed", tmp_path / "hy4_kernels.hip.h", tmp_path / "hy4_embed.cu")
    host = Entry("hy4", tmp_path / "hy4_main.hip.cpp", tmp_path / "hy4.cu")
    modules = compile_entries("gpucc", tmp_path, [header, host], tmp_path)
    command, = calls
    cut = command.index("--next")
    assert "--fp-strict" in command[:cut] and "--external-math" in command[cut:]
    assert "--device-helper=fp16_bits_to_f32" in command[:cut]
    assert "--device-helper=fp16_bits_to_f32" not in command[cut:]
    assert command.count("-DHY4_CUDA=1") == 2
    assert [arg for arg in command[:cut] if arg.startswith("--device-entry=")] == [
        "--device-entry=k_embed_hc", "--device-entry=k_hyb_pack",
        "--device-entry=k_f2h", "--device-entry=k_add_f2h",
    ]
    assert modules[header] != modules[host]
    wide = MODULE.replace(".b32 arg1", ".u64 arg1").replace(
        "ld.param.b32 %r1", "ld.param.u64 %d1")
    assert '"l"(n)' in inline("k", "ll", "float* p, size_t n", wide)
    with pytest.raises(ValueError, match="ABI changed"):
        inline("k", "ll", "float* p, size_t n", MODULE)


def test_nonfinite_preserves_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    src = tmp_path / "verify_kernels.cu"
    entry = Entry("nonfinite", src, tmp_path / "nonfinite.cu")
    compile_entries("gpucc", tmp_path, [entry], tmp_path)
    command, = calls
    assert "--fp-strict" in command and "--external-math" not in command
    assert "--device-entry=logits_nonfinite_kernel" in command
    assert not any(arg.startswith("-D") for arg in command)
    launch = "logits_nonfinite_kernel<<<grid,256,0,st>>>(x,n,per,flags);"
    src.write_text("namespace strata::kernels {\nnamespace {\n"
                   "__global__ void logits_nonfinite_kernel(const float* x,int n,int per,uint32_t* flags){\n"
                   "flags[0]=0;\n}\n}\nvoid run(){"+launch+"}\n}\n")
    module = MODULE.replace("k(", "logits_nonfinite_kernel(").replace(
        "arg1)", "arg1, .param .b32 arg2, .param .u64 arg3)").replace(
        "mov.u32 %r2, %tid.x;", "ld.param.b32 %r2, [arg2];\nld.param.u64 %d3, [arg3];")
    outputs = render(entry, module)
    assert launch in outputs[entry.output]
    assert "using ::gpucc_nonfinite::logits_nonfinite_kernel;" in outputs[entry.output]
    assert "flags[0]=0;" not in outputs[entry.output]
    assert "flags[0]=0;" in outputs[entry.output.with_suffix(".reference.cuh")]
    assert '"l"(flags)' in outputs[entry.output.with_suffix(".kernels.cu")]
    direct_launches(entry, outputs)
    assert "logits_nonfinite_kernel(grid,256,0,st, x,n,per,flags)" in outputs[entry.output]
    bridge = outputs[entry.output.with_suffix(".cuh")]
    assert module in bridge and "&x, &n, &per, &flags" in bridge
    assert "cuKernelGetFunction" in bridge
    with pytest.raises(ValueError, match="self-contained"):
        direct_launches(entry, render(entry, module + "\n.extern .func f();"))
    for replacement in (launch + launch, launch.replace(",0,st", ",0")):
        invalid = render(entry, module)
        invalid[entry.output] = invalid[entry.output].replace(launch, replacement)
        with pytest.raises(ValueError):
            direct_launches(entry, invalid)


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


@pytest.mark.parametrize("mapped", [False, True])
def test_per_unit_selection_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapped: bool) -> None:
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    jobs = [Entry(g, tmp_path / (g + "_src.cu"), tmp_path / (g + ".cu"), mapped)
            for g in ("gdn", "elementwise", "gr", "nonfinite")]
    compile_entries("gpucc", tmp_path, jobs, tmp_path, batch_units=True)
    command, = calls
    assert "--next" not in command
    assert command.count("--per-unit-math") == 1
    assert command.count("--next-unit") == 3
    first = command.index("--next-unit")
    second = command.index("--next-unit", first+1)
    boundary = command.index("--next-unit", second+1)
    assert "--device-only" in command[:first] and "--device-only" in command[second:boundary]
    assert "--device-helper=softplus_dev" in command[first:second]
    assert ("--device-helper=strata_spin_pause" in command[first:second]) == mapped
    for name in ("signal_done_kernel", "copy_i32_from_mapped_kernel", "doorbell_ring_kernel",
                 "doorbell_wait_kernel", "copy_from_mapped_kernel", "scatter_rows_kernel",
                 "copy_rows_from_mapped_kernel", "scatter_rows_and_signal_kernel",
                 "scatter_rows_and_signal_fixed_kernel"):
        flag = f"--device-entry={name}"
        assert command.count(flag) == int(mapped)
        assert (flag in command[first:second]) == mapped
    assert command[:boundary].count("--external-math") == 3
    assert "--external-math" not in command[boundary:]
    assert "--fp-strict" in command[boundary:]
    assert "--device-entry=logits_nonfinite_kernel" in command[boundary:]


def test_cuda_job_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    jobs = [Entry(g, tmp_path / (g + "_src.cu"), tmp_path / (g + ".cu"))
            for g in ("gdn", "hy4", "gr", "ncx", "routing", "elementwise", "nonfinite")]
    modules = compile_entries("gpucc", tmp_path, jobs, tmp_path)
    command, = calls
    cuts = [-1, *(i for i, flag in enumerate(command) if flag == "--next"), len(command)]
    whole, hy4, ncx, routing, elementwise, nonfinite = [
        command[start + 1:end] for start, end in zip(cuts, cuts[1:])
    ]
    assert "--device-only" in whole and "--outdir" in whole
    assert all(str(jobs[i].source) in whole for i in (0, 2))
    assert modules[jobs[0]].parent == modules[jobs[2]].parent
    assert len(set(modules.values())) == len(jobs)
    assert "--fp-strict" in nonfinite and "--external-math" not in nonfinite
    assert [arg for arg in nonfinite if arg.startswith("--device-entry=")] == [
        "--device-entry=logits_nonfinite_kernel"
    ]
    assert "--external-math" in elementwise and "--fp-strict" not in elementwise
    assert [arg for arg in elementwise if arg.startswith("--device-helper=")] == [
        "--device-helper=f16_from_f32", "--device-helper=bf16_from_f32",
        "--device-helper=softplus_dev"
    ]
    assert not any(arg.startswith("--device-helper=") for arg in routing + nonfinite)
    assert "--fp-strict" in routing and "--external-math" not in routing
    assert "--external-math" in ncx and "--fp-strict" not in ncx
    assert [arg for arg in routing if arg.startswith("--device-entry=")] == [
        "--device-entry=k_route_count", "--device-entry=k_route_scan", "--device-entry=k_route_scatter"
    ]
    assert "-DHY4_CUDA=1" in hy4 and "-DHY4_CUDA=1" not in ncx
    assert "-arch=sm_120" in ncx and "-arch=sm_86" in hy4
    assert "--device-entry=k_hy4_arch_probe" in hy4
    assert "--device-entry=k_bf16_to_f32_sm120" in ncx


@pytest.mark.skipif("GPUCC_TEST_COMPILER" not in os.environ, reason="needs gpucc")
def test_parallel_device_modules(tmp_path: Path) -> None:
    entries = []
    for group, value in (("gdn", 11), ("gr", 17)):
        src = tmp_path / f"native_{group}.cu"
        src.write_text(f"__global__ void same(int* out) {{ out[0]={value}; }}")
        entries.append(Entry(group, src, tmp_path / f"{group}.cu"))
    compiler = os.environ["GPUCC_TEST_COMPILER"]
    together = compile_entries(compiler, tmp_path, entries, tmp_path)
    assert together[entries[0]].read_bytes() != together[entries[1]].read_bytes()
    for item in entries:
        alone = compile_entries(compiler, tmp_path, [item], tmp_path)
        assert alone[item].read_bytes() == together[item].read_bytes()


@pytest.mark.skipif("GPUCC_TEST_COMPILER" not in os.environ, reason="needs gpucc")
@pytest.mark.parametrize("bad", [
    ["--fp-strict", "--external-math"],
    ["--fp-contract=fast", "--fp-strict"],
    ["--fp-literals=nvcc"],
])
def test_invalid_first_math_mode_preserves_batch(tmp_path: Path, bad: list[str]) -> None:
    inputs = [tmp_path / f"{name}.cu" for name in ("first", "last")]
    for source in inputs:
        source.write_text("__global__ void k(int* x){x[0]=1;}")
        source.with_suffix(".ptx").write_bytes(b"prior")
    cmd = [os.environ["GPUCC_TEST_COMPILER"], "--outdir", str(tmp_path), "--per-unit-math",
           "--device-only", *bad, str(inputs[0]), "--next-unit", "--device-only",
           "--fp-strict", str(inputs[1])]
    result = subprocess.run(cmd, capture_output=True, timeout=60)
    assert result.returncode == 1 and b"requires" in result.stderr
    for source in inputs:
        assert source.with_suffix(".ptx").read_bytes() == b"prior"


@pytest.mark.skipif("GPUCC_TEST_COMPILER" not in os.environ, reason="needs gpucc")
def test_parallel_named_modules(tmp_path: Path) -> None:
    compiler = os.environ["GPUCC_TEST_COMPILER"]
    entries = []
    for i, group in enumerate(("routing", "nonfinite", "split_trace")):
        src = tmp_path / f"{group}.cu"
        src.write_text("".join(
            f"__global__ void {name}(int* p) {{ p[0]={i}; }}\n"
            for name in ("k_route_count", "k_route_scan", "k_route_scatter",
                         "logits_nonfinite_kernel", "k_route_trace")
        ))
        entries.append(Entry(group, src, tmp_path / f"out_{group}.cu"))
    modules = compile_entries(compiler, tmp_path, entries, tmp_path, batch_units=True)
    for item in entries:
        reference = compile_entries(compiler, tmp_path, [item], tmp_path)[item]
        assert modules[item] != reference
        assert modules[item].read_bytes() == reference.read_bytes()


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

    # A later module can compile successfully but fail the Strata ABI checks.
    # Keep the entire previous generation in that case.
    previous = {p: p.read_bytes() for p in tmp_path.glob("hy4.*")}
    src.write_text(unit.replace("*p = 1", "*p = 3"))
    invalid = tmp_path / "invalid.cu"
    invalid.write_text("__global__ void unrelated(int* out) { out[0]=4; }")
    failed = subprocess.run(command + ["--also", "gr", str(invalid), str(tmp_path / "gr.cu")],
                            capture_output=True, text=True)
    assert failed.returncode and "down_silu" in failed.stderr
    assert previous == {p: p.read_bytes() for p in tmp_path.glob("hy4.*")}
    assert not list(tmp_path.glob("gr.*"))


@pytest.mark.skipif("GPUCC_TEST_COMPILER" not in os.environ, reason="needs gpucc")
def test_split_launchers_preserve_64_bit_capacity(tmp_path: Path) -> None:
    src = tmp_path / "kernels.cu"
    src.write_text("""#include "kernels.hpp"
namespace fnx {
namespace {
__global__ void k_route_count(const int* ids, int n, unsigned* cnt) {
    atomicAdd(cnt,1u);
}
__global__ void k_route_trace(const int* ids, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap) {
    if (threadIdx.x>=n) return;
    const unsigned long long at=atomicAdd(len,1ull);
    if (at<cap) trace[at]=ids[threadIdx.x];
}
}
void route_count(const int* ids,int n,unsigned* cnt,cudaStream_t st) {
    k_route_count<<<1,256,0,st>>>(ids,n,cnt);
}
}
""")
    entry = Entry("split_trace", src, tmp_path / "split_trace.cu")
    module = compile_entries(os.environ["GPUCC_TEST_COMPILER"], tmp_path, [entry], tmp_path)[entry]
    outputs = render(entry, module.read_text())
    host = outputs[entry.output]
    assert host.startswith('#include "split_trace.cuh"')
    assert "using ::gpucc_split_trace::k_route_count;" in host
    assert "k_route_count<<<1,256,0,st>>>(ids,n,cnt);" in host
    kernels = outputs[entry.output.with_suffix(".kernels.cu")]
    assert '"l"(cap)' in kernels and "atom.global.add.u64" in kernels
    assert "bra gpucc_done;" in kernels
    src.write_text(src.read_text().replace("unsigned long long cap", "int cap"))
    with pytest.raises(ValueError, match="ABI changed"):
        render(entry, module.read_text())
