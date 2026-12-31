"""Stage a verified GPUIR GGUF helper next to a Windows Strata GPUCC build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

EXE = "strata-gguf-preflight.exe"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(terminal, run, sm, geometry=False):
    crate = terminal / "crates" / "strata-gguf-preflight"
    for name in ("Cargo.toml", "Cargo.lock", "src/lib.rs", "src/main.rs"):
        if digest(crate / name) != digest(run / name):
            raise ValueError(f"GPUIR source mismatch: {name}")
    arch = run / f"sm_{sm}"
    log = (arch / "build.log").read_text(encoding="utf-8")
    tests = (arch / "test.log").read_text(encoding="utf-8")
    # A development run can share the stable prefix and add more functions.
    selected = re.findall(r"^GPUIR CUDA selected=(.*)$", log, re.M)
    leaves = re.findall(r"^GPUIR CUDA leaves=(.*)$", log, re.M)
    expected = ["ggml_type_geometry", "scalar_bytes"] if geometry else ["scalar_bytes"]
    if not (sorted(selected) == expected and leaves == [str(len(expected))]
            and re.search(rf"^GPUIR CUDA device=.*\bsm_{sm}$", log, re.M)
            and re.search(r"test result: ok\. [1-9]\d* passed; 0 failed;", tests)):
        raise ValueError(f"missing successful GPUIR build or tests for sm_{sm}")
    return arch / "release" / EXE


def verify(terminal, folder, probe, recorded):
    # Import the target checkout's implementation, without writing pyc files.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(terminal))
    from strata_control import gguf_preflight as reader, native_helpers as helpers

    os.environ[helpers.ENABLE_ENV] = "off"
    expected = reader.inspect_metadata(probe)
    os.environ[helpers.ENABLE_ENV] = "gguf-preflight"
    os.environ[helpers.DIR_ENV] = str(folder)
    if helpers.program("gguf-preflight") != folder / EXE:
        raise ValueError("Strata failed to select the staged program")
    # The public API can fall back to Python. Check the native response too.
    native = reader._native_inspect(probe)
    if native is None or native != recorded or reader.inspect_metadata(probe) != native:
        raise ValueError("native GGUF response missing or different from the GPUIR run")
    # Protocol 1 omits these optional keys for the empty test shard.
    normalised = {"split": False, "split_role": None, "dense_dimensions": {}, **native}
    if normalised != expected:
        raise ValueError("native GGUF response missing or different from Python")


def compile_helper(build, repo, gpuir, nvme):
    # The consumer mode builds in an isolated directory and refuses to
    # overwrite an executable or replace the shared Rust backend DLL.
    with tempfile.TemporaryDirectory(dir=build) as export:
        env = dict(os.environ, STRATA_REPO=str(repo), GPUIR_NVME_DIR=str(nvme),
                   GPUIR_STRATA_OUT=export)
        proc = subprocess.run(["cmd.exe", "/d", "/c", "strata-test.cmd"], cwd=gpuir,
                              env=env, stdout=subprocess.PIPE, text=True, timeout=900)
        print(proc.stdout, end="")
        proc.check_returncode()
        evidence = [line.removeprefix("Evidence ") for line in proc.stdout.splitlines()
                    if line.startswith("Evidence ")]
        if len(evidence) != 1:
            raise ValueError("expected one GPUIR evidence directory")
        run = Path(evidence[0]).resolve(strict=True)
        if not run.is_relative_to(nvme) or digest(Path(export) / EXE) != digest(
                run / "sm_86" / "release" / EXE):
            raise ValueError("GPUIR export does not match its run")
        return run


def stage(build, run, sm, gpuir, nvme, geometry=False):
    if geometry and not run:
        raise ValueError("geometry requires an existing two-function GPUIR run")
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    values = dict(re.findall(r"^([A-Za-z0-9_]+):\w+=(.+)$", cache, re.M))
    if not Path(values.get("GPUCC_EXECUTABLE", "")).is_file():
        raise ValueError("expected a configured GPUCC build")
    terminal = Path(values["CMAKE_HOME_DIRECTORY"]).parent / "terminal"
    if gpuir:
        run = compile_helper(build, terminal.parent, gpuir, nvme)
    source = check_inputs(terminal, run, sm, geometry)
    probe = run / "probe.gguf"
    response = json.loads((run / f"sm_{sm}" / "response.json").read_text(encoding="utf-8"))
    if response.get("protocol") != 1 or response.get("ok") is not True:
        raise ValueError("invalid GPUIR protocol evidence")
    fingerprint = digest(source)
    root = build / (f"gpuir-sm{sm}-geometry" if geometry else f"gpuir-sm{sm}")
    root.mkdir(exist_ok=True)
    dest = root / fingerprint
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "helper"
            folder.mkdir()
            shutil.copyfile(source, folder / EXE)
            if digest(folder / EXE) != fingerprint:
                raise ValueError("GPUIR binary changed during staging")
            verify(terminal, folder, probe, response["result"])
            folder.rename(dest)
    elif digest(dest / EXE) != fingerprint:
        raise ValueError("staged binary changed")
    verify(terminal, dest, probe, response["result"])
    # Publish data, never shell code. Strata only recognises explicitly
    # enabled helpers. The caller chooses which session to opt in.
    activation = root / "helper.json"
    metadata = {"sm": sm, "helper": str(dest / EXE), "directory": str(dest),
                "protocol": 1, "sha256": fingerprint, "run": str(run)}
    if geometry:
        metadata["functions"] = ["ggml_type_geometry", "scalar_bytes"]
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False, encoding="ascii") as out:
        json.dump(metadata, out)
    os.replace(out.name, activation)
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="trusted GPUIR strata-test output")
    mode.add_argument("--gpuir", type=Path, help="local GPUIR checkout with a built backend")
    parser.add_argument("--nvme", type=Path, help="existing GPUIR scratch directory")
    parser.add_argument("--sm", required=True, choices=("86", "120"))
    parser.add_argument("--geometry", action="store_true", help="require both geometry and scalar_bytes")
    args = parser.parse_args()
    try:
        if bool(args.gpuir) != bool(args.nvme):
            parser.error("--gpuir requires --nvme, and vice versa")
        stage(args.build.resolve(strict=True), args.run and args.run.resolve(strict=True), args.sm,
              args.gpuir and args.gpuir.resolve(strict=True), args.nvme and args.nvme.resolve(strict=True),
              args.geometry)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))
