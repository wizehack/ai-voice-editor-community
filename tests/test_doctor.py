"""Failure-contract checks for the agent-facing diagnostic command."""

import contextlib
import io
import json
import subprocess
import unittest
from unittest.mock import patch

from ai_voice_editor.cli import main


# Stable fixture representing a minimal build usable by the planned editor.
MINIMAL_FILTERS = """Filters:
 ... acrossfade AA->A
 ... adelay A->A
 ... afade A->A
 ... apad A->A
 ... aresample A->A
 ... asetpts A->A
 ... astats A->A
 ... atempo A->A
 ... atrim A->A
 ... concat N->N
 ... loudnorm A->A
 ... silencedetect A->A
"""


def fake_run(command, **kwargs):
    if command[-1] == "-filters":
        return subprocess.CompletedProcess(command, 0, MINIMAL_FILTERS, "")
    name = command[0].split("/")[-1]
    return subprocess.CompletedProcess(command, 0, f"{name} version fixture\n", "")


class DoctorContractTests(unittest.TestCase):
    def run_doctor(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["doctor", *args])
        return code, json.loads(output.getvalue())

    @patch("ai_voice_editor.diagnostics.shutil.which", return_value=None)
    def test_missing_tools_returns_json_failure(self, _which):
        code, report = self.run_doctor()
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["filters"]["check"], "not_run")
        self.assertIsNone(report["filters"]["missing_required"])
        self.assertEqual(len(report["errors"]), 2)

    @patch("ai_voice_editor.diagnostics.shutil.which", side_effect=lambda n: f"/tools/{n}")
    @patch("ai_voice_editor.diagnostics.subprocess.run", side_effect=fake_run)
    def test_optional_filters_do_not_block_core_runtime(self, _run, _which):
        code, report = self.run_doctor()
        self.assertEqual(code, 0)
        self.assertEqual(report["filters"]["missing_required"], [])
        self.assertFalse(report["filters"]["optional"]["rubberband"])
        self.assertTrue(report["warnings"])
        self.assertIn("doctor", report["implemented_commands"])
        self.assertEqual(len(report["implemented_commands"]), len(set(report["implemented_commands"])))

    @patch("ai_voice_editor.diagnostics.shutil.which", side_effect=lambda n: f"/tools/{n}")
    def test_missing_required_filter_blocks_runtime(self, _which):
        def missing_filter(command, **kwargs):
            result = fake_run(command, **kwargs)
            if command[-1] == "-filters":
                result.stdout = result.stdout.replace(" ... atrim A->A\n", "")
            return result
        with patch("ai_voice_editor.diagnostics.subprocess.run", side_effect=missing_filter):
            code, report = self.run_doctor()
        self.assertEqual(code, 1)
        self.assertEqual(report["filters"]["missing_required"], ["atrim"])

    @patch("ai_voice_editor.diagnostics.shutil.which", side_effect=lambda n: f"/tools/{n}")
    def test_tool_timeout_returns_json_failure(self, _which):
        with patch("ai_voice_editor.diagnostics.subprocess.run",
                   side_effect=subprocess.TimeoutExpired(["ffmpeg"], 0.5)):
            code, report = self.run_doctor("--timeout", "0.5")
        self.assertEqual(code, 1)
        self.assertTrue(all("timed out" in error for error in report["errors"]))

    @patch("ai_voice_editor.diagnostics.shutil.which", side_effect=lambda n: f"/tools/{n}")
    def test_filter_command_failure_is_not_reported_as_missing_filters(self, _which):
        def failed_filters(command, **kwargs):
            if command[-1] == "-filters":
                return subprocess.CompletedProcess(command, 2, "", "unsupported")
            return fake_run(command, **kwargs)
        with patch("ai_voice_editor.diagnostics.subprocess.run", side_effect=failed_filters):
            code, report = self.run_doctor()
        self.assertEqual(code, 1)
        self.assertEqual(report["filters"]["check"], "failed")
        self.assertIsNone(report["filters"]["missing_required"])

    def test_invalid_timeout_is_rejected(self):
        for value in ("0", "-1", "nan", "inf", "61", "bad"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main(["doctor", "--timeout", value])
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
