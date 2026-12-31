"""Run native comparisons in a new directory from an x64 VS developer shell."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
INVENTORY = ROOT / "docs/oracle/inventory.csv"
HOST = ["cl-2ee19060d840", "fp-f6898e85587a"]
DEVICE = ["nvcc-e52b5cefde1a", "nvcc-d45fc4c0cee2", "nvcc-1855d8344329",
          "nvcc-c7f64d89fd6b"]
EXPECTED = {
    "msvc-strict": [("binary32 C/C++ vs MSVC", 327680), ("binary64 C/C++ vs MSVC", 327680),
                    ("C literal", 19), ("C++ literal", 19)],
    **{"nvcc-sm"+sm: [(f"SM{sm} fp_ops", 458752), (f"SM{sm} fp_ops64", 589824),
                      ("literal", 10)] for sm in ("86", "120")},
}


def evaluate(name, code, output):
    rows = re.findall(r"^(?:-- )?([^\r\n]+?) mismatch=(\d+)/(\d+)(?=\s|$)",
                      output.decode("utf8", "replace"), re.M)
    expected = EXPECTED.get(name, [])
    ok = (code == 0 and output.count(b"mismatch=") == len(expected)
          and [(label, int(bad), int(n)) for label, bad, n in rows] ==
          [(label, 0, n) for label, n in expected])
    return {"exit": code, "ok": ok, "references": (HOST if name == "msvc-strict"
            else DEVICE) if expected else [], "comparisons": [
                {"label": label, "mismatch": int(bad), "total": int(n)} for label, bad, n in rows]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpucc", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cc = args.gpucc.resolve(strict=True)
    with INVENTORY.open(encoding="utf8") as stream:
        missing = set(HOST + DEVICE).difference(row["id"] for row in csv.DictReader(stream))
    if missing:
        parser.error(f"Review changed reference rows: {sorted(missing)}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "gpucc": digest(cc),
              "inputs": {f: digest(TESTS/f) for f in ("fp_host.cmake", "fp_host_driver.cpp",
                         "cpp_test_common.cmake", "ieee754.cu", "fp_ops.cu")}, "cases": {}}

    report["inventory"] = digest(INVENTORY)
    report["runner"] = digest(Path(__file__))

    def run(name, *cmd):
        proc = subprocess.run(list(map(str, cmd)), cwd=output, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=600)
        (output/(name+".log")).write_bytes(proc.stdout)
        report["cases"][name] = evaluate(name, proc.returncode, proc.stdout)
        ok = report["cases"][name]["ok"]
        print(name, proc.returncode, ok, flush=True)
        return ok

    report["versions"] = {}
    for tool, flag in (("cl", "/?"), ("nvcc", "--version")):
        banner = subprocess.check_output([tool, flag], stderr=subprocess.STDOUT, cwd=output)
        report["versions"][tool] = re.search(rb"\d+\.\d+\.\d+", banner)[0].decode()
    run("msvc-strict", "cmake", f"-Dcompiler={cc.as_posix()}", "-P",
        TESTS/"fp_host.cmake")
    if run("nvcc-reference", "nvcc", "-std=c++17", "--fmad=false", "--ftz=false",
           "--prec-div=true", "--prec-sqrt=true", "-gencode",
           "arch=compute_120,code=sm_120", "-gencode", "arch=compute_86,code=sm_86",
           TESTS/"ieee754.cu", "-lcuda", "-o", "reference.exe"):
        for sm in ("86", "120"):
            ptx = output/f"ops-{sm}.ptx"
            if run("emit-"+sm, cc, "--fp-strict", "--fp-literals=nvcc", "-arch=sm_"+sm,
                   TESTS/"fp_ops.cu", "-o", ptx):
                run("nvcc-sm"+sm, output/"reference.exe", ptx, sm, "nvcc")
    report["passed"] = len(report["cases"]) == 6 and all(c["ok"] for c in report["cases"].values())
    (output/"results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
