import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from strata_bf16 import render


def fixture():
    signatures = {"naive": 5, "warp": 5, "pair_warp": 8, "split": 6}
    definitions = []
    calls = []
    for mode, count in signatures.items():
        name = f"bf16_gemv_{mode}_kernel"
        args = [f"x{i}" for i in range(count)]
        params = ", ".join("int " + arg for arg in args)
        definitions.append(f"__global__ void {name}({params}) {{ if (x0) {{ return; }} }}")
        calls.extend([f"{name}<<<grid, threads, 0, stream>>>({', '.join(args)});"]
                     * (2 if mode == "warp" else 1))
    return "\n".join([*definitions, "inline void finish() {}", *calls])


def test_launch_argument_order():
    host = render(fixture())
    assert "<<<" not in host
    assert host.count("gpucc_bf16::launch(") == 4
    assert "void* args[] = {&x0, &x1, &x2, &x3, &x4, &x5, &x6, &x7};" in host
    assert host.count("bf16_gemv_warp_kernel(grid, threads, 0, stream, x0") == 2
    assert "inline void finish() {}" in host


@pytest.mark.parametrize("before,after", [
    ("inline void finish", "int lost;\ninline void finish"),
    ("x0) { return; }", "x0) { return; "),
    ("grid, threads", "grid"),
    ("int x4", "int x4, int x5"),
    ("bf16_gemv_split_kernel", "new_name"),
])
def test_reject_unknown_layout(before, after):
    with pytest.raises(ValueError):
        render(fixture().replace(before, after))
