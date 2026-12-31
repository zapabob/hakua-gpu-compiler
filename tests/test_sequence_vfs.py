"""Exercise Windows VFS reuse against an edit with unchanged metadata."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "nt" or "GPUCC_TEST_COMPILER" not in os.environ,
                    reason="requires Windows GPUCC")
@pytest.mark.parametrize("shadow", [False, True], ids=["same-metadata", "new-local-include"])
def test_header_changes_between_jobs(tmp_path: Path, shadow: bool) -> None:
    compiler = os.environ["GPUCC_TEST_COMPILER"]
    include = tmp_path / "include"
    include.mkdir()
    header = include / "value.h"
    edited = tmp_path / "value.h" if shadow else header
    source = tmp_path / "read.cu"
    header.write_bytes(b"#define V 11\n")
    original = header.stat()
    source.write_bytes(b'#include "value.h"\n__global__ void read_value(int* x){x[0]=V;}\n')
    outputs = [tmp_path / f"out{i}.ptx" for i in range(3)]
    command = [compiler]
    for i, output in enumerate(outputs):
        if i:
            command.append("--next")
        command.extend([f"-I{include}", str(source), "-o", str(output)])
    # PP start is flushed only after the input slab has been uploaded.
    with subprocess.Popen(command, env={**os.environ, "GPUCC_TRACE": "1"},
                          stderr=subprocess.PIPE) as process:
        assert process.stderr is not None
        try:
            for line in process.stderr:
                if b"[TRACE] PP start" in line:
                    edited.write_bytes(b"#define V 22\n")
                    os.utime(edited, ns=(original.st_atime_ns, original.st_mtime_ns))
                    break
            _, trace = process.communicate(timeout=60)
        finally:
            if process.poll() is None:
                process.kill()
        assert process.returncode == 0, trace
    reference = tmp_path / "reference.ptx"
    subprocess.run([compiler, f"-I{include}", str(source), "-o", str(reference)],
                   check=True, timeout=60)
    assert outputs[0].read_bytes() != reference.read_bytes()
    assert outputs[1].read_bytes() == outputs[2].read_bytes() == reference.read_bytes()
    assert trace.count(b"identical upload, reusing GPU VFS") == 1


@pytest.mark.skipif(os.name != "nt" or "GPUCC_TEST_COMPILER" not in os.environ,
                    reason="requires Windows GPUCC")
@pytest.mark.parametrize("indirect", [False, True], ids=["literal", "nested-macro"])
def test_header_discovery_matches_preload(tmp_path: Path, indirect: bool) -> None:
    include = tmp_path / "include"
    include.mkdir()
    source = tmp_path / "kernels.cu"
    source.write_text('// Issue #123\n#include <outer.h>\n'
                      '__global__ void k(int* p){p[0]=VALUE;}\n')
    (include / "outer.h").write_text(
        '#define CHOICE "inner.h"\n#include CHOICE\n' if indirect else
        '#if __has_include("inner.h")\n#include "inner.h"\n'
        '#else\n#include "inner.h"\n#endif\n')
    (include / "inner.h").write_text("#define VALUE 73\n")
    (include / "unused.h").write_text("#define UNUSED 99\n")
    cmd = [os.environ["GPUCC_TEST_COMPILER"], f"-I{include}", str(source)]
    env = {**os.environ, "GPUCC_TRACE": "1"}
    env.pop("GPUCC_PRELOAD_ALL", None)
    result = subprocess.run([*cmd, "-o", str(tmp_path / "fast.ptx")],
                            env=env, capture_output=True, check=True, timeout=60)
    expected = b"headers=preload" if indirect else b"headers=literal files=3 "
    assert expected in result.stderr
    assert any(line.startswith(b"gpucc: compiler GPU ") and b") sm_" in line and b" SMs=" in line
               for line in result.stderr.splitlines())
    env["GPUCC_PRELOAD_ALL"] = "1"
    subprocess.run([*cmd, "-o", str(tmp_path / "all.ptx")], env=env, check=True, timeout=60)
    assert (tmp_path / "fast.ptx").read_bytes() == (tmp_path / "all.ptx").read_bytes()


@pytest.mark.skipif(os.name != "nt" or "GPUCC_TEST_COMPILER" not in os.environ,
                    reason="requires Windows GPUCC")
@pytest.mark.parametrize("slots", [0, 1, 2])
def test_sequence_output_staging(tmp_path: Path, slots: int) -> None:
    compiler = os.environ["GPUCC_TEST_COMPILER"]
    (tmp_path / "copy.cu").write_text(
        '__global__ void copy(int *p) { p[threadIdx.x] = 7; }\n', encoding="ascii")
    for name in ("one", "two"):
        (tmp_path / f"{name}.c").write_text(f"int {name}(void) {{return 7;}}\n",
                                            encoding="ascii")
    (tmp_path / "out").mkdir()
    first = ["--device-only", "copy.cu", "-o", "first.ptx"]
    second = (["-c", "--batch-size", str(3 - slots), "--outdir", "out", "one.c", "two.c"]
              if slots else ["--device-only", "copy.cu", "-o", "second.ptx"])
    result = subprocess.run([compiler, *first, "--next", *second], cwd=tmp_path,
                            env=dict(os.environ, GPUCC_TRACE="1"), capture_output=True,
                            check=True, timeout=60)
    capacity = 8388608 if slots else 0
    assert f"[TRACE-STAGING] slots={slots} slot_bytes={capacity}".encode() in result.stderr
    if not slots:
        assert (tmp_path / "first.ptx").read_bytes() == (tmp_path / "second.ptx").read_bytes()
        return
    for name in ("one", "two"):
        subprocess.run([compiler, "-c", f"{name}.c", "-o", "ref.obj"],
                       cwd=tmp_path, check=True, timeout=60)
        assert (tmp_path / "out" / f"{name}.obj").read_bytes() == (tmp_path / "ref.obj").read_bytes()
