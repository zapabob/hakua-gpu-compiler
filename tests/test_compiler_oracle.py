"""Offline regression checks for the documentation snapshot and comparison gates."""
import csv
import json
from pathlib import Path
import sys
import unittest
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compiler_catalog as catalog
import compiler_oracle as oracle


class OracleTests(unittest.TestCase):
    def test_snapshot(self):
        folder = oracle.INVENTORY.parent
        sources = json.loads((folder / "sources.json").read_text(encoding="utf8"))
        with oracle.INVENTORY.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({key: value["url"] for key, value in sources.items()}, catalog.SOURCES)
        self.assertEqual(Counter(r["source"] for r in rows),
                         {k: v["count"] for k, v in sources.items()})
        self.assertEqual({r["gpucc"] for r in rows}, {"untested"})
        identifiers = {r["id"]: r["identifier"] for r in rows}
        self.assertEqual(len(identifiers), len(rows))
        self.assertEqual([identifiers[k] for k in oracle.HOST + oracle.DEVICE],
                         ["/fp:strict", "/fp:strict", "--fmad", "--ftz", "--prec-div", "--prec-sqrt"])
        self.assertTrue({"_MSC_VER", "vector", "N2347", "fma", "IMAGE_REL_AMD64_REL32"}
                        <= set(identifiers.values()))

    def test_evidence(self):
        evidence = json.loads(oracle.INVENTORY.with_name("verified.json").read_text(encoding="utf8"))
        self.assertEqual(evidence["inventory"], oracle.digest(oracle.INVENTORY))
        self.assertTrue(evidence["passed"])
        self.assertEqual(set(evidence["cases"]), set(oracle.EXPECTED) |
                         {"emit-86", "emit-120", "nvcc-reference"})
        for name, case in evidence["cases"].items():
            self.assertTrue(case["ok"])
            self.assertEqual(case["exit"], 0)
            self.assertEqual([(c["label"], c["mismatch"], c["total"]) for c in case["comparisons"]],
                             [(label, 0, n) for label, n in oracle.EXPECTED.get(name, [])])

    def test_reject_partial_or_wrong_run(self):
        name = "nvcc-sm86"
        log = (b"SM86 fp_ops mismatch=0/458752 distinct fused results=1385\r\n"
               b"SM86 fp_ops64 mismatch=0/589824 distinct fused results=423\r\n"
               b"literal mismatch=0/10\r\n")
        self.assertTrue(oracle.evaluate(name, 0, log)["ok"])
        for bad in (b"", log + log, log.replace(b"0/10", b"1/10"), log.replace(b"/10", b"/1"),
                    log.replace(b"SM86", b"SM120"), log.split(b"literal")[0]):
            self.assertFalse(oracle.evaluate(name, 0, bad)["ok"])
        self.assertFalse(oracle.evaluate(name, 77, log)["ok"])


if __name__ == "__main__":
    unittest.main()
