"""Bind selected kernels from original Strata translation units to GPU PTX."""

import argparse
import re
import subprocess
from pathlib import Path

# CUDA inline PTX constraints in source parameter order.
GROUPS = {
    "gdn": {
        "conv_silu": "lllllr",
        "gate_softplus": "llllr",
        "beta_sigmoid": "lr",
        "l2_norm": "lff",
        "out_norm": "llllf",
    },
    "hy4": {
        "k_hy4_arch_probe": "l",
        "k_dfly_logp_top64": "lrlll",
    },
    "ncx": {
        "k_bf16_to_f32_sm120": "llr",
        "k_bf16_relu2_to_f32_sm120": "llrf",
        "k_f32_to_bf16_sm120": "llr",
        "k_bf16_to_f16_sm120": "llr",
        "k_bf16_scale_to_f32_sm120": "llrf",
    },
}


def unique(pattern: str, source: str) -> re.Match[str]:
    """Reject absent and ambiguous definitions."""
    matches = list(re.finditer(pattern, source, re.M))
    if len(matches) != 1:
        raise ValueError(f"expected one match for {pattern}, got {len(matches)}")
    return matches[0]


def inline(name: str, abi: str, params: str, module: str) -> str:
    """Bind gpucc PTX input registers to nvcc inline assembly operands."""
    pattern = rf"^\.visible \.entry {name}\((.*)\)\n(?:\.maxntid .*\n)?"
    entry = unique(pattern + r"\{\n([\s\S]*?)\n\}\n(?=\n|\Z)", module)
    body = entry[2].removesuffix("ret;").replace("%", "%%")
    # An early return exits only this wrapper. Branch within the scoped
    # assembly block so NVCC still owns the actual kernel epilogue.
    if "ret;" in body:
        body = body.replace("ret;", "bra gpucc_done;") + "\ngpucc_done:\n"
    operands = []
    for i, (arg, param, code) in enumerate(
        zip(params.split(","), entry[1].split(","), abi, strict=True)
    ):
        arg = arg.strip()
        label = re.search(r"\b(\w+)$", arg)
        if not label:
            raise ValueError(arg)
        kind = "l" if "*" in arg else {"float": "f", "int": "r"}[arg.split()[0]]
        ty, reg, bits = ("u64", "d", 64) if code == "l" else ("b32", "r", 32)
        if kind != code or param.strip() != f".param .{ty} arg{i}":
            raise ValueError(f"ABI changed for {name} argument {arg}")
        operands.append(f'"{code}"({label[1]})')
        load = f"ld.param.{ty} %%{reg}{i}, [arg{i}];"
        if body.count(load) != 1:
            raise ValueError(f"missing {load}")
        body = body.replace(load, f"mov.b{bits} %%{reg}{i}, %{i};")
    if re.search(r"ld\.param\.[^\n]*\[arg\d+\]", body) or "ret;" in body:
        raise ValueError(f"unsupported control flow or parameter in {name}")
    # Avoid shadowing nvcc operand registers (e.g. %r1) inside the block.
    body = re.sub(r"%%([rdhp])(?=[0-9<])", r"%%gpucc_\1", body)
    return (
        '\n    asm volatile(R"gpucc({\n' + body + '})gpucc"\n'
        '        : : ' + ", ".join(operands) + ' : "memory");\n'
    )


def update(path: Path, text: str) -> None:
    """Avoid costly NVCC recompiles when gpucc emits unchanged code."""
    data = text.encode("utf8")
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def main() -> None:
    """Generate a build-local CUDA translation unit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("compiler")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.read_bytes().decode("utf-8").replace("\r\n", "\n")
    group = GROUPS[args.group]
    defs = {}
    for name in group:
        signature = r"^__global__\s+void\s+(?:__launch_bounds__\(\d+\)\s+)?"
        match = unique(signature + name + r"\(([^()]*)\)\s*\{", source)
        end = source.index("\n}", match.end()) + 2
        definition = source[match.start() : end]
        if definition.count("{") != definition.count("}") or "#" in re.sub(
            r"(?m)^[ \t]*#pragma[ \t]+unroll[ \t]*$", "", definition
        ):
            raise ValueError(f"unsupported body in {name}")
        defs[name] = (match, end)
    ptx = args.output.with_suffix(".ptx")
    sm = 120 if args.group == "ncx" else 86
    # GDN helpers share pointers and constants across kernel definitions.
    # Compile the original device module as a whole to retain their scope.
    selection = (["--device-only"] if args.group == "gdn" else
                 [f"--device-entry={name}" for name in group])
    subprocess.run(
        [args.compiler, "--external-math", f"-arch=sm_{sm}"]
        + selection
        + [f"-I{args.include}", f"-I{args.source.parent}"]
        + (["-DHY4_CUDA=1"] if args.group == "hy4" else [])
        + [str(args.source), "-o", str(ptx)],
        check=True,
    )
    module = ptx.read_text(encoding="utf8")
    originals = []
    if args.group == "gdn":
        start = unique(r"^constexpr int S = [0-9]+;", source).start()
        stop = defs["conv_silu"][0].start()
        if not start < stop or "__global__" in source[start:stop]:
            raise ValueError("unexpected GDN helper layout")
        originals.append(source[start:stop])
    kernels = []
    declarations = []
    for name, (match, end) in sorted(
        defs.items(), key=lambda item: item[1][1], reverse=True
    ):
        originals.append(source[match.start() : end])
        body = inline(name, group[name], match[1], module)
        kernels.append(match[0] + body + "}")
        declarations.append("extern " + match[0][:-1].rstrip() + ";")
        # NCX defines these in an anonymous namespace. Import only the
        # selected names into it and leave all existing launches intact.
        alias = f"using ::gpucc_{args.group}::{name};"
        source = source[: match.start()] + alias + source[end :]
    if args.group == "gdn":
        # Only host launchers and the width constant remain in this TU.
        # Leave the original helper definitions in the NVCC test oracle.
        for name in ("warp_sum", "norm_sum", "sigmoid"):
            helper = unique(
                rf"^__device__ __forceinline__ float {name}\([^()]*\)\s*\{{[^{{}}]*\}}",
                source,
            )
            source = source[:helper.start()] + source[helper.end():]
    prefix = (
        "#pragma once\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n"
        "#include <cuda_bf16.h>\n#include <cstdint>\n"
    )
    ns = f"namespace gpucc_{args.group} {{\n"
    include = f'#include "{args.group}.cuh"\n'
    update(
        args.output.with_suffix(".cuh"),
        prefix + ns + "\n".join(declarations) + "\n}\n",
    )
    helpers = []
    for name in sorted(set(re.findall(r"call \(result\), gpucc_math_(\w+),", module))):
        if name not in {"logf", "log1pf", "tanhf", "expf", "fast_expf", "rsqrtf"}:
            raise ValueError(f"unexpected math symbol {name}")
        intrinsic = "__expf" if name == "fast_expf" else name
        helpers.append(
            f'extern "C" __device__ __noinline__ float gpucc_math_{name}(float x) '
            f'{{ return {intrinsic}(x); }}\n'
        )
    compiled = include + "".join(helpers) + ns + "\n".join(kernels) + "\n}\n"
    if args.group == "gdn":
        compiled = compiled.replace("gpucc_math_", "gpucc_gdn_math_")
    update(args.output.with_suffix(".kernels.cu"), compiled)
    # Test-only NVCC reference. Preserve the exact original kernel bodies.
    update(args.output.with_suffix(".reference.cuh"), "\n".join(originals) + "\n")
    anchor = {"hy4": "using namespace hy4;", "ncx": "namespace ncx::sm120 {",
              "gdn": "namespace strata::kernels {"}[args.group]
    start = unique("^" + re.escape(anchor) + "$", source).start()
    source = source[:start] + include + source[start:]
    update(args.output, source)


if __name__ == "__main__":
    main()
