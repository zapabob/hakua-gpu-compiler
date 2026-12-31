"""Run with uv run --no-project python -IB tests/strata_gpuir_test.py."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import strata_gpuir as tool


class StagingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.build = base / "build"
        self.run_dir = base / "evidence"
        self.arch = self.run_dir / "sm_120"
        self.helper = self.arch / "release" / tool.EXE
        self.manifest = self.build / "gpuir-sm120" / "helper.json"
        self.build.mkdir()
        (self.build / "CMakeCache.txt").write_text(
            f"GPUCC_EXECUTABLE:FILEPATH={sys.executable}\n"
            f"CMAKE_HOME_DIRECTORY:INTERNAL={base / 'engine'}\n", encoding="utf-8")
        for root in (self.run_dir, base / "terminal/crates/strata-gguf-preflight"):
            (root / "src").mkdir(parents=True)
            for name in ("Cargo.toml", "Cargo.lock", "src/lib.rs", "src/main.rs"):
                (root / name).write_text(name, encoding="utf-8")
        self.helper.parent.mkdir(parents=True)
        self.helper.write_bytes(b"not an executable")
        (self.arch / "build.log").write_text(
            "GPUIR CUDA selected=scalar_bytes\nGPUIR CUDA device=sm_120\nGPUIR CUDA leaves=1\n")
        (self.arch / "test.log").write_text("test result: ok. 12 passed; 0 failed;")
        (self.arch / "response.json").write_text('{"protocol":1,"ok":true,"result":{}}')

    def stage(self):
        with contextlib.redirect_stdout(io.StringIO()):
            tool.stage(self.build, self.run_dir, "120", None, None)

    @mock.patch.object(tool, "verify")
    def test_geometry_requires_exact_pair_and_separate_manifest(self, verify):
        self.stage()
        stable = self.manifest.read_bytes()
        log = self.arch / "build.log"
        pair = "GPUIR CUDA selected=ggml_type_geometry\n" + log.read_text().replace("leaves=1", "leaves=2")
        for bad in (log.read_text(), pair.replace("geometry", "other"),
                    pair.replace("leaves=2", "leaves=1"), pair + "GPUIR CUDA selected=scalar_bytes\n"):
            log.write_text(bad)
            with self.assertRaisesRegex(ValueError, "missing successful"):
                tool.stage(self.build, self.run_dir, "120", None, None, geometry=True)
        log.write_text(pair)
        with self.assertRaisesRegex(ValueError, "missing successful"):
            self.stage()
        with contextlib.redirect_stdout(io.StringIO()):
            tool.stage(self.build, self.run_dir, "120", None, None, geometry=True)
        manifest = self.build / "gpuir-sm120-geometry/helper.json"
        self.assertEqual(json.loads(manifest.read_bytes())["functions"], ["ggml_type_geometry", "scalar_bytes"])
        self.assertEqual(self.manifest.read_bytes(), stable)

    def test_bad_evidence(self):
        for name, text, diagnostic in [
                ("src/lib.rs", "changed", "source mismatch"),
                ("sm_120/build.log", "GPUIR CUDA leaves=0", "missing successful"),
                ("sm_120/test.log", "test result: FAILED", "missing successful"),
                ("sm_120/response.json", '{"protocol":2,"ok":true}', "protocol")]:
            with self.subTest(file=name):
                path = self.run_dir / name
                old = path.read_bytes()
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, diagnostic):
                    self.stage()
                path.write_bytes(old)
                self.assertFalse(self.manifest.exists())

    def test_reject_experimental_selection(self):
        log = self.arch / "build.log"
        stable = log.read_text()
        for line in ("scalar_bytes,geometry", "scalar_bytes_v2",
                     "scalar_bytes\nGPUIR CUDA selected=geometry"):
            with self.subTest(selection=line):
                log.write_text(stable.replace("scalar_bytes", line))
                with self.assertRaisesRegex(ValueError, "missing successful"):
                    self.stage()
        log.write_text(stable.replace("leaves=1", "leaves=2"))
        with self.assertRaisesRegex(ValueError, "missing successful"):
            self.stage()
        self.assertFalse(self.manifest.exists())

    @mock.patch.object(tool, "verify")
    def test_last_good_activation(self, verify):
        self.stage()
        previous = self.manifest.read_bytes()
        dest = Path(json.loads(previous)["helper"])
        self.assertEqual(dest.read_bytes(), self.helper.read_bytes())
        self.helper.write_bytes(b"replacement")
        verify.side_effect = ValueError("no native response")
        with self.assertRaisesRegex(ValueError, "no native response"):
            self.stage()
        self.assertEqual(self.manifest.read_bytes(), previous)
        self.assertEqual(dest.read_bytes(), b"not an executable")

    @mock.patch.object(tool, "verify")
    def test_reject_modified_binary(self, verify):
        self.stage()
        dest = Path(json.loads(self.manifest.read_bytes())["helper"])
        dest.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "staged binary changed"):
            self.stage()


if __name__ == "__main__":
    unittest.main()
