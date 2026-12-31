from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from strata_qsa_defaults import project


def test_projection_preserves_bodies_and_rejects_drift(tmp_path):
    api = tmp_path / "include/strata/kernels"
    api.mkdir(parents=True)
    names = ["native_qsa_indexer", "native_qsa", "native_rope"]
    functions = ["hakua_apply_native_qsa_indexer_defaults",
                 "hakua_apply_native_qsa_indexer_generate_defaults"]
    for name in names:
        (api / f"{name}.hpp").write_text(f"void {name}_set_enabled(bool enabled);\n")
    header = api / "native_qsa_indexer.hpp"
    header.write_text(header.read_text() + "".join(f"void {fn}();\n" for fn in functions))
    src = tmp_path / "src/kernels/native_qsa_indexer_defaults.cpp"
    src.parent.mkdir(parents=True)
    source = "".join(f'#include "strata/kernels/{name}.hpp"\n' for name in names)
    source += "#include <cstdlib>\n#include <cstring>\nnamespace strata::kernels {\n"
    source += "".join(f"void {fn}() {{ native_rope_set_enabled(true); }}\n" for fn in functions) + "}\n"
    src.write_text(source)
    projected = project(tmp_path)
    assert projected.count("{ native_rope_set_enabled(true); }") == 2
    assert projected.count('extern "C++"') == 5
    for bad in ("#include <vector>\n" + source, source + "#define X 1\n",
                source.replace("defaults()", "defaults(int n)")):
        src.write_text(bad)
        with pytest.raises(ValueError):
            project(tmp_path)
    src.write_text(source)
    header.write_text(header.read_text().replace("bool enabled", "int enabled"))
    with pytest.raises(ValueError, match="setter signature"):
        project(tmp_path)
