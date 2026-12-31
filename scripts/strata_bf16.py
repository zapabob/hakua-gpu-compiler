"""Preserve Strata's BF16 host policy and route its launches to GPUCC PTX."""

import argparse
from collections import Counter
from pathlib import Path
import re


def render(source: str) -> str:
    # One contiguous group of device definitions, with no host declarations
    # between them. Do not guess about a changed translation unit layout.
    start = source.index("__global__")
    end = source.index("inline void finish(", start)
    region = re.sub(r"//[^\n]*", "", source[start:end])
    kernels = []
    declaration = re.compile(r"\s*__global__\s+void\s+(\w+)\s*\(([^()]*)\)\s*\{")
    offset = 0
    while region[offset:].strip():
        match = declaration.match(region, offset)
        if not match:
            raise ValueError("unexpected declaration between BF16 kernels")
        kernels.append(match.groups())
        offset = match.end()
        depth = 1
        while depth and offset < len(region):
            char = region[offset]
            if char in "#'\"" or region.startswith("/*", offset):
                raise ValueError("unsupported BF16 kernel body")
            depth += (char == "{") - (char == "}")
            offset += 1
        if depth:
            raise ValueError("unbalanced BF16 kernel body")
    expected = {"bf16_gemv_naive_kernel": 5, "bf16_gemv_warp_kernel": 5,
                "bf16_gemv_pair_warp_kernel": 8, "bf16_gemv_split_kernel": 6}
    if len(kernels) != 4 or source.count("__global__") != 4 or {
            name: len(params.split(",")) for name, params in kernels} != expected:
        raise ValueError("unexpected BF16 kernel signatures")
    wrappers = []
    for name, params in kernels:
        params = params.replace("__restrict__", "__restrict")
        names = [param.split()[-1] for param in params.split(",")]
        if any(not param.isidentifier() for param in names):
            raise ValueError("unsupported kernel parameter")
        args = ", ".join("&" + param for param in names)
        wrappers.append(f"""
void {name}(unsigned blocks, unsigned threads, unsigned shared_bytes,
            cudaStream_t stream, {params}) {{
    void* args[] = {{{args}}};
    gpucc_bf16::launch("{name}", blocks, threads, shared_bytes, stream, args);
}}
""")
    calls = Counter()

    def launch(match):
        name, config = match.groups()
        if name not in expected or len(config.split(",")) != 4:
            raise ValueError("unsupported BF16 launch")
        calls[name] += 1
        return f"{name}({config}, "

    host = re.sub(r"(\w+)<<<([^<>;]+)>>>\s*\(", launch, source[end:])
    if calls != Counter(list(expected) + ["bf16_gemv_warp_kernel"]) or "<<<" in host:
        raise ValueError("unexpected BF16 launches")
    return source[:start] + "".join(wrappers) + host


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.source.read_text(encoding="utf-8")), encoding="utf-8")
