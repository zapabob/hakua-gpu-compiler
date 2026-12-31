"""Bind selected kernels from original Strata translation units to GPU PTX."""

import argparse
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

# CUDA inline PTX constraints in source parameter order.
GROUPS = {
    "nonfinite": {"logits_nonfinite_kernel": "lrrl"},
    "split_trace": {
        "k_route_count": "lrl",
        "k_route_trace": "lrrlll",
    },
    "routing": {
        "k_route_count": "lrl",
        "k_route_scan": "lrlll",
        "k_route_scatter": "lrrllll",
    },
    "elementwise": {
        "embedding_gather_kernel": "llllrrrl",
        "scale_kernel": "llf",
        "add_kernel": "lll",
        "silu_kernel": "ll",
        "to_f16_kernel": "lll",
        "to_bf16_kernel": "lll",
        "gdn_gate_kernel": "lllll",
        "rms_norm_weighted_kernel": "llllf",
    },
    "gr": {
        "down_silu": "lrf",
        "pre_gated": "lllrrf",
        "post": "llllrrf",
        "post_multi": "llllrrflll",
    },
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
    "hy4_embed": {
        "k_embed_hc": "lllr",
        "k_hyb_pack": "llllr",
        "k_f2h": "lll",
        "k_add_f2h": "llll",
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
    pattern = rf"^\.visible \.entry {re.escape(name)}\((.*)\)\n(?:\.maxntid .*\n)?"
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
        kind = "l" if "*" in arg or arg.startswith(("long long ", "unsigned long long ", "int64_t ", "uint64_t ", "size_t ")) else {"float": "f", "int": "r"}[arg.split()[0]]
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


@dataclass(frozen=True)
class Entry:
    group: str
    source: Path
    output: Path


def compile_entries(compiler: str, include: Path, entries: list[Entry], folder: Path,
                    *, batch_units: bool = False) -> dict[Entry, Path]:
    """Share a GPU wave for a common preprocessor and target, preserving per-file math."""
    batches = {}
    for entry in entries:
        group = entry.group
        sm = 120 if group == "ncx" else 86
        maths = "--fp-strict" if group in ("routing", "split_trace", "nonfinite", "hy4_embed") else "--external-math"
        flags = [f"-arch=sm_{sm}", f"-I{include}", f"-I{entry.source.parent}"]
        selection = (["--device-only"] if group in ("gdn", "gr") else
                     [f"--device-entry={name}" for name in GROUPS[group]])
        if group == "elementwise":
            selection.extend(["--device-helper=f16_from_f32", "--device-helper=bf16_from_f32",
                              "--device-helper=softplus_dev"])
        if group == "hy4_embed":
            selection.append("--device-helper=fp16_bits_to_f32")
        if group in ("hy4", "hy4_embed"):
            flags.append("-DHY4_CUDA=1")
        if batch_units:
            selection.insert(0, maths)
        else:
            flags.insert(0, maths)
            flags.extend(selection)
            selection = []
        batches.setdefault(tuple(flags), []).append((entry, selection))

    command = [compiler]
    modules = {}
    for index, (options, batch) in enumerate(batches.items()):
        if index:
            command.append("--next")
        command.extend(options)
        if batch_units and len(batch) > 1:
            command.append("--per-unit-math")
        for i, (item, selection) in enumerate(batch):
            if i and batch_units:
                command.append("--next-unit")
            command.extend(selection)
            command.append(str(item.source))
        if len(batch) == 1:
            dest = folder / (item.group + ".ptx")
            modules[item] = dest
            command.extend(["-o", str(dest)])
        else:
            dest = folder / str(index)
            dest.mkdir()
            command.extend(["--outdir", str(dest)])
            for item, _ in batch:
                modules[item] = dest / (item.source.stem + ".ptx")
    if len(set(modules.values())) != len(entries):
        raise ValueError("duplicate PTX output")
    subprocess.run(command, check=True)
    return modules


def main() -> None:
    """Generate a build-local CUDA translation unit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("compiler")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include", type=Path, required=True)
    parser.add_argument("--batch-units", action="store_true")
    parser.add_argument("--also", nargs=3, action="append", default=[],
                        metavar=("GROUP", "SOURCE", "OUTPUT"))
    args = parser.parse_args()
    entries = [Entry(args.group, args.source, args.output)]
    for group, source, output in args.also:
        if group not in GROUPS or any(item.group == group for item in entries):
            parser.error(f"unknown or repeated group: {group}")
        entries.append(Entry(group, Path(source), Path(output)))
    # Validate every module before publishing any of the generated wrappers.
    outputs = {}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        modules = compile_entries(args.compiler, args.include, entries, Path(tmp), batch_units=args.batch_units)
        for entry, path in modules.items():
            for target, text in render(entry, path.read_bytes().decode("utf8")).items():
                if target in outputs:
                    raise ValueError(f"duplicate entry output: {target}")
                outputs[target] = text
    for target, text in outputs.items():
        update(target, text)


def render(args: Entry, module: str) -> dict[Path, str]:
    source = args.source.read_bytes().decode("utf-8").replace("\r\n", "\n")
    group = GROUPS[args.group]
    defs = {}
    for name in group:
        signature = r"^__global__\s+void\s+(?:__launch_bounds__\(\d+\)\s+)?"
        if name == "pre_gated":
            signature = r"^template<bool Fused>\s+" + signature[1:]
        match = unique(signature + name + r"\(([^()]*)\)\s*\{", source)
        end = source.index("\n}", match.end()) + 2
        definition = source[match.start() : end]
        if definition.count("{") != definition.count("}") or "#" in re.sub(
            r"(?m)^[ \t]*#pragma[ \t]+unroll[ \t]*$", "", definition
        ):
            raise ValueError(f"unsupported body in {name}")
        defs[name] = (match, end)
    originals = []
    if args.group == "hy4_embed":
        for const in ("HID", "NHC"):
            originals.append(unique(rf"^constexpr int {const} = [0-9]+;", source)[0])
        originals.append(unique(
            r"^__device__ __forceinline__ float fp16_bits_to_f32\([^()]*\)\s*\{[^{}]*\}", source
        )[0])
    if args.group == "elementwise":
        softplus = unique(r"^__device__ __forceinline__ float softplus_dev\([^()]*\)\s*\{[^{}]*\}", source)
        originals.append(softplus[0])
    if args.group in ("gdn", "gr"):
        constant, first = ("S", "conv_silu") if args.group == "gdn" else ("THREADS", "down_silu")
        start = unique(rf"^constexpr int {constant} = [0-9]+;", source).start()
        stop = defs[first][0].start()
        if not start < stop or "__global__" in source[start:stop]:
            raise ValueError("unexpected device helper layout")
        originals.append(source[start:stop])
    kernels = []
    declarations = []
    for name, (match, end) in sorted(
        defs.items(), key=lambda item: item[1][1], reverse=True
    ):
        originals.append(source[match.start() : end])
        if name == "pre_gated":
            declarations.append(match[0][:-1].rstrip() + ";")
            for index, literal in enumerate(("false", "true")):
                spec = match[0].replace("template<bool Fused>", "template<>")
                spec = spec.replace("pre_gated(", f"pre_gated<{literal}>(")
                declarations.append(spec[:-1].rstrip() + ";")
                body = inline(f"{name}${index}", group[name], match[1], module)
                kernels.append(spec + body + "}")
        else:
            body = inline(name, group[name], match[1], module)
            kernels.append(match[0] + body + "}")
            declarations.append("extern " + match[0][:-1].rstrip() + ";")
        # NCX defines these in an anonymous namespace. Import only the
        # selected names into it and leave all existing launches intact.
        alias = f"using ::gpucc_{args.group}::{name};"
        source = source[: match.start()] + alias + source[end :]
    # Drop inlined definitions only when the remaining source has no callers.
    helper_names = {
        "elementwise": ("softplus_dev",),
        "gdn": ("warp_sum", "norm_sum", "sigmoid"),
        "gr": ("sigmoid", "scale_zero_bias"),
    }
    for name in helper_names.get(args.group, ()):
        helper = unique(
            rf"^__device__ __forceinline__ float {name}\([^()]*\)\s*\{{[^{{}}]*\}}",
            source,
        )
        remaining = source[:helper.start()] + source[helper.end():]
        if not re.search(rf"\b{name}\b", remaining):
            source = remaining
    prefix = (
        "#pragma once\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n"
        "#include <cuda_bf16.h>\n#include <cstdint>\n"
    )
    ns = f"namespace gpucc_{args.group} {{\n"
    include = f'#include "{args.group}.cuh"\n'
    header = prefix + ns + "\n".join(declarations) + "\n}\n"
    helpers = []
    for name in sorted(set(re.findall(r"call \(result\), gpucc_math_(\w+),", module))):
        if name not in {"exp", "logf", "log1pf", "tanhf", "expf", "fast_expf", "rsqrtf"}:
            raise ValueError(f"unexpected math symbol {name}")
        intrinsic = "__expf" if name == "fast_expf" else name
        scalar = "double" if name == "exp" else "float"
        helpers.append(
            f'extern "C" __device__ __noinline__ {scalar} gpucc_math_{name}({scalar} x) '
            f'{{ return {intrinsic}(x); }}\n'
        )
    compiled = include + "".join(helpers) + ns + "\n".join(kernels) + "\n}\n"
    if args.group in ("gdn", "gr", "elementwise"):
        compiled = compiled.replace("gpucc_math_", f"gpucc_{args.group}_math_")
    anchor = {"hy4": "using namespace hy4;", "hy4_embed": "namespace hy4 {", "ncx": "namespace ncx::sm120 {",
              "routing": "namespace {",
              "split_trace": '#include "kernels.hpp"',
              "elementwise": "namespace strata::kernels {",
              "nonfinite": "namespace strata::kernels {",
              "gr": "namespace strata::kernels {", "gdn": "namespace strata::kernels {"}[args.group]
    start = unique("^" + re.escape(anchor) + "$", source).start()
    source = source[:start] + include + source[start:]
    return {
        args.output: source,
        args.output.with_suffix(".ptx"): module,
        args.output.with_suffix(".cuh"): header,
        args.output.with_suffix(".kernels.cu"): compiled,
        args.output.with_suffix(".reference.cuh"): "\n".join(originals) + "\n",
    }


if __name__ == "__main__":
    main()
