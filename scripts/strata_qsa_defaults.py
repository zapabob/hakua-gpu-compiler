"""Project the primitive ABI used by Strata's QSA defaults translation unit."""

import argparse
from pathlib import Path
import re


def project(engine: Path) -> str:
    root = engine / "include/strata/kernels"
    source = (engine / "src/kernels/native_qsa_indexer_defaults.cpp").read_text(encoding="utf-8")
    headers = ["native_qsa_indexer", "native_qsa", "native_rope"]
    includes = [f'"strata/kernels/{name}.hpp"' for name in headers] + ["<cstdlib>", "<cstring>"]
    if re.findall(r"(?m)^\s*#include\s+(\S+)", source) != includes:
        raise ValueError("unexpected QSA defaults includes")
    body = re.sub(r"(?m)^\s*#include[^\n]*", "", source)
    if "#" in body or body.count("namespace strata::kernels {") != 1:
        raise ValueError("unsupported QSA configuration")
    imports = []
    for name in headers:
        header = (root / f"{name}.hpp").read_text(encoding="utf-8")
        declaration = f"void {name}_set_enabled(bool enabled);"
        if header.splitlines().count(declaration) != 1:
            raise ValueError(f"unexpected {name} setter signature")
        imports.append('extern "C++" ' + declaration)
    api = (root / "native_qsa_indexer.hpp").read_text(encoding="utf-8")
    for suffix in ("defaults", "generate_defaults"):
        name = "hakua_apply_native_qsa_indexer_" + suffix
        signature = re.search(rf"(?m)^void {name}\([^()]*\)", body)
        if not signature or " ".join(signature.group().split()) + ";" not in " ".join(api.split()):
            raise ValueError(f"unexpected {name} signature")
        body = body.replace(signature.group(), 'extern "C++" ' + signature.group(), 1)
    return ('namespace std {\nextern "C" char* getenv(const char* key);\n'
            'extern "C" int strcmp(const char* a, const char* b);\n}\n'
            'namespace strata::kernels {\n' + "\n".join(imports) + "\n}\n" + body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(project(args.engine), encoding="utf-8")
