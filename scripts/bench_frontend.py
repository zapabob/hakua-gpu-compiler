"""Compare two GPUCC binaries on interleaved C, C++ and CUDA jobs."""

import argparse
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def benchmark(binary, cases, rounds, folder):
    command = [str(binary.resolve(strict=True))]
    outputs = []
    for index, (flags, suffix) in enumerate(cases * (rounds + 1)):
        if index:
            command.append("--next")
        output = folder / f"job{index}.{suffix}"
        command.extend(["--profile", *flags, "-o", str(output)])
        outputs.append(output)
    start = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, env=dict(os.environ, GPUCC_TRACE="1"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    elapsed = time.perf_counter() - start
    log = result.stdout.decode("utf8", errors="replace")
    if result.returncode:
        raise RuntimeError(log[-2000:])

    def median_round(pattern):
        values = [float(v) for v in re.findall(pattern, log)]
        if len(values) != len(outputs):
            raise ValueError(f"missing profile measurements for {pattern}")
        # Discard the complete first round, including lazy CUDA initialisation.
        width = len(cases)
        return statistics.median(sum(values[i:i+width]) for i in range(width, len(values), width))

    dfa = median_round(r"\[dfa=([\d.]+)")
    pass0 = median_round(r"Pass0=([\d.]+)")
    pp = median_round(r"PP=([\d.]+)ms")
    wall = median_round(r"Wall_Total=([\d.]+)")
    if len(cases) == 1 and cases[0][1] == "obj":
        decl = median_round(r"Decl=([\d.]+)ms")
        print(f"{binary.name} declaration and C++ lowering={decl:.2f}ms")
    print(f"{binary.name} VFS DFA stage={dfa:.2f}ms Pass0={pass0:.2f}ms "
          f"PP={pp:.2f}ms warm round={wall:.2f}ms whole process={elapsed:.3f}s")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--cpp-source", type=Path, help="Measure one native C++ source in isolation")
    parser.add_argument("--engine", type=Path, help="Strata engine directory for GR CUDA input")
    parser.add_argument("--split-trace", action="store_true",
                        help="Include the split engine count and trace kernels with --engine")
    parser.add_argument("--directives", type=Path, help="seq_directives.c from gpu_sequence")
    parser.add_argument("--rounds", type=int, default=4, choices=range(1, 11))
    args = parser.parse_args()
    if args.split_trace and not args.engine:
        parser.error("--split-trace requires --engine")
    cases = [(["-c", "tests/win64_min.c"], "obj"), (["-c", "tests/cpp_ranges.cpp"], "obj")]
    if args.cpp_source:
        if args.engine or args.directives:
            parser.error("--cpp-source cannot be combined with mixed workload inputs")
        cases = [(["--cxx-backend=gpu", "-c", str(args.cpp_source.resolve(strict=True))], "obj")]
    elif args.engine:
        engine = args.engine.resolve(strict=True)
        cases.append((["--device-only", "--external-math", f"-I{engine / 'include'}",
                       str(engine / "src/kernels/cuda/native_gr_postops.cu")], "ptx"))
    else:
        cases.append((["--device-only", "tests/ptx_kernels.cu"], "ptx"))
    if args.split_trace:
        split = engine / "src/split/src"
        cases.append((["--device-entry=k_route_count", "--device-entry=k_route_trace",
                       "--fp-strict", f"-I{engine / 'include'}", f"-I{split}",
                       str(split / "kernels.cu")], "ptx"))
    if args.directives:
        cases.append((["-c", str(args.directives.resolve(strict=True))], "obj"))

    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        reference = benchmark(args.baseline, cases, args.rounds, Path(first))
        actual = benchmark(args.candidate, cases, args.rounds, Path(second))
        for old, new in zip(reference, actual, strict=True):
            if not old.stat().st_size or old.read_bytes() != new.read_bytes():
                raise ValueError(f"empty or different output for {old.name}")
        print(f"{len(reference)} byte-identical outputs including warm-up")


if __name__ == "__main__":
    main()
