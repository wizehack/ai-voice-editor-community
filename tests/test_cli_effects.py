"""JSON/exit-code integration for the effect-enabled CLI."""

import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave


class EffectsCLIContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audio = self.root / "input.wav"
        with wave.open(str(self.audio), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            values = [round(5000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(32000)]
            output.writeframes(struct.pack("<" + "h" * len(values), *values))
        self.project = self.root / "project.json"
        self.plan = {
            "schema_version": 1,
            "audio_format": {"sample_rate": 16000, "channels": 1, "sample_width": 2},
            "sentences": [{"id": "S001", "source": {"path": "input.wav", "start_frame": 0, "end_frame": 32000}}],
        }

    def save(self, edit):
        self.plan["sentences"][0]["edit"] = edit
        self.project.write_text(json.dumps(self.plan), encoding="utf-8")

    def invoke(self, *arguments, no_path=False):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        if no_path:
            environment["PATH"] = ""
        return subprocess.run(
            [sys.executable, "-m", "ai_voice_editor", *map(str, arguments)],
            env=environment, cwd=self.root, capture_output=True, text=True, timeout=15,
        )

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for tempo integration tests")
    def test_speed_cli_reports_estimate_then_measured_render_and_comparison(self):
        self.save({"speed": 1.25, "gain_db": -3})
        validation = self.invoke("validate", self.project)
        self.assertEqual(validation.returncode, 0, validation.stderr + validation.stdout)
        planned = json.loads(validation.stdout)
        self.assertIsNone(planned["edited_frames"])
        self.assertFalse(planned["edited_frames_exact"])
        for command, destination, extra in (
            ("render", self.root / "rendered", []),
            ("compare", self.root / "comparison", ["--sentence", "S001", "--context", "0"]),
        ):
            with self.subTest(command=command):
                response = self.invoke(command, self.project, "--output-dir", destination, *extra)
                self.assertEqual(response.returncode, 0, response.stderr + response.stdout)
                report = json.loads(response.stdout)
                self.assertEqual((report["status"], report["command"]), ("ok", command))
                filename = "audio.wav" if command == "render" else "ab.wav"
                with wave.open(str(destination / filename), "rb") as source:
                    self.assertEqual(report["total_frames"], source.getnframes())

    def test_cli_invalid_effect_and_missing_ffmpeg_return_json_errors(self):
        self.save({"speed": True})
        invalid = self.invoke("validate", self.project)
        self.assertEqual(invalid.returncode, 1)
        self.assertEqual(json.loads(invalid.stdout)["status"], "error")
        self.assertNotIn("Traceback", invalid.stderr)
        self.save({"speed": 1.25})
        destination = self.root / "missing"
        missing = self.invoke("render", self.project, "--output-dir", destination, no_path=True)
        self.assertEqual(missing.returncode, 1, missing.stderr + missing.stdout)
        self.assertEqual(json.loads(missing.stdout)["error"]["code"], "ffmpeg_not_found")
        self.assertNotIn("Traceback", missing.stderr)
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
