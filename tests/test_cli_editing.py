"""CLI integration: JSON results, module entry point, and error exit codes."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave


class EditingCLIContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "input.wav"
        with wave.open(str(self.source), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes(struct.pack("<hhhh", 100, -200, 300, -400))
        self.project = self.root / "project.json"
        self.project.write_text(json.dumps({
            "schema_version": 1,
            "audio_format": {"sample_rate": 8000, "channels": 1, "sample_width": 2},
            "sentences": [{"id": "S001", "source": {"path": "input.wav", "start_frame": 0, "end_frame": 4}, "edit": {"pause_after_frames": 2}}],
        }))

    def invoke(self, *arguments, timeout=20):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        return subprocess.run(
            [sys.executable, "-m", "ai_voice_editor", *map(str, arguments)],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=timeout,
        )

    def test_cli_inspect_validate_render_and_compare(self):
        requests = [
            ("inspect", self.source),
            ("validate", self.project),
            ("render", self.project, "--output-dir", self.root / "rendered"),
            ("compare", self.project, "--sentence", "S001", "--context", "0", "--gap-ms", "0", "--output-dir", self.root / "comparison"),
        ]
        for arguments in requests:
            with self.subTest(command=arguments[0]):
                result = self.invoke(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                report = json.loads(result.stdout)
                self.assertEqual((report["schema_version"], report["status"]), (1, "ok"))
        self.assertTrue((self.root / "rendered" / "audio.wav").is_file())
        self.assertTrue((self.root / "comparison" / "ab.wav").is_file())

    def test_operational_failure_is_json_and_usage_failure_is_exit_two(self):
        result = self.invoke("inspect", self.root / "missing.wav")
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual((report["schema_version"], report["status"]), (1, "error"))
        self.assertTrue(report["error"])
        self.assertNotIn("Traceback", result.stderr)
        bad_usage = self.invoke("render", self.project)
        self.assertEqual(bad_usage.returncode, 2)
        self.assertTrue(bad_usage.stderr)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "Named pipes are unavailable on this platform")
    def test_nonregular_inputs_are_rejected_without_blocking(self):
        fifo = self.root / "input.fifo"
        os.mkfifo(fifo)
        for command in ("inspect", "validate"):
            for target in (fifo, self.root):
                with self.subTest(command=command, target=target.name):
                    # No writer opens the FIFO. An attempted blocking read
                    # would hit this subprocess guard and fail the test.
                    result = self.invoke(command, target, timeout=3)
                    self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
                    self.assertEqual(json.loads(result.stdout)["status"], "error")
                    self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
