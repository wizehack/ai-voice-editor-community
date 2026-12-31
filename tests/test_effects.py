"""Behavioral checks for optional speed/gain processing.

The isolated sinusoid is a synthetic measurement signal, not music or speech.
These tests measure duration, amplitude and boundaries; they do not certify
pronunciation, perceptual quality or naturalness.
"""

from array import array
import hashlib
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
from unittest.mock import patch
import wave

from ai_voice_editor.editing import (
    EditorError, compare_sentence, render_project, validate_project,
)


FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None


def write_pcm(path, pcm, rate=16000, channels=2):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm)


def read_pcm(path):
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        return params, source.readframes(params.nframes)


def samples(pcm):
    result = array("h")
    result.frombytes(pcm)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EffectsContractTests(unittest.TestCase):
    rate = 16000
    frame_size = 4
    lead_frames = 4000
    speech_frames = 64000
    trail_frames = 4000

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audio = self.root / "input.wav"
        self.project = self.root / "project.json"
        prefix = [(1000 + i % 97, -2000 - i % 53) for i in range(self.lead_frames)]
        tone = [
            (round(6000 * math.sin(2 * math.pi * 440 * i / self.rate)),
             round(3500 * math.sin(2 * math.pi * 440 * i / self.rate)))
            for i in range(self.speech_frames)
        ]
        suffix = [(-4000 - i % 31, 3000 + i % 73) for i in range(self.trail_frames)]
        values = [sample for frame in prefix + tone + suffix for sample in frame]
        self.pcm = struct.pack("<" + "h" * len(values), *values)
        write_pcm(self.audio, self.pcm)
        a, b, c = self.lead_frames, self.lead_frames + self.speech_frames, len(self.pcm) // 4
        self.plan = {
            "schema_version": 1,
            "audio_format": {"sample_rate": self.rate, "channels": 2, "sample_width": 2},
            "sentences": [
                {"id": "S001", "source": {"path": "input.wav", "start_frame": 0, "end_frame": a}},
                {"id": "S002", "source": {"path": "input.wav", "start_frame": a, "end_frame": b}},
                {"id": "S003", "source": {"path": "input.wav", "start_frame": b, "end_frame": c}},
            ],
        }
        self.save()

    def save(self, edit=None):
        if edit is not None:
            self.plan["sentences"][1]["edit"] = edit
        self.project.write_text(json.dumps(self.plan), encoding="utf-8")

    def assert_no_output(self, destination):
        self.assertFalse(destination.exists(), "A failed render must not publish output")
        self.assertEqual(list(self.root.glob(f".{destination.name}.tmp-*")), [])

    def assert_original_untouched(self, digest_before):
        self.assertEqual(digest(self.audio), digest_before)

    def test_baseline_ignores_effects_and_identity_is_pcm_exact_without_ffmpeg(self):
        original_hash = digest(self.audio)
        self.save({"speed": 1.5, "gain_db": 6})
        with patch.dict(os.environ, {"PATH": ""}), patch("subprocess.run") as runner:
            baseline = render_project(self.project, self.root / "baseline", mode="baseline")
            self.save({"speed": 1, "gain_db": 0.0})
            identity = render_project(self.project, self.root / "identity")
            runner.assert_not_called()
        for label, result in (("baseline", baseline), ("identity", identity)):
            self.assertEqual(result["total_frames"], len(self.pcm) // 4)
            self.assertEqual(read_pcm(self.root / label / "audio.wav")[1], self.pcm)
        self.assert_original_untouched(original_hash)

    def test_validation_distinguishes_speed_estimate_from_measured_length(self):
        self.save({"speed": 1.25, "gain_db": -3})
        with patch("subprocess.run") as runner:
            result = validate_project(self.project)
            runner.assert_not_called()
        self.assertIsNone(result["edited_frames"])
        self.assertFalse(result["edited_frames_exact"])
        self.assertTrue(result["requires_ffmpeg"])
        nominal = self.lead_frames + round(self.speech_frames / 1.25) + self.trail_frames
        self.assertEqual(result["estimated_edited_frames"], nominal)
        self.save({"gain_db": -3})
        gain = validate_project(self.project)
        self.assertTrue(gain["edited_frames_exact"])
        self.assertFalse(gain["requires_ffmpeg"])
        self.assertEqual(gain["edited_frames"], len(self.pcm) // 4)

    def test_effect_limits_are_valid_and_invalid_values_fail_validation(self):
        for speed, gain in ((0.5, -24), (1, 0), (2.0, 12.0)):
            with self.subTest(valid_speed=speed, valid_gain=gain):
                self.save({"speed": speed, "gain_db": gain})
                self.assertEqual(validate_project(self.project)["status"], "ok")
        invalid = {
            "speed": (True, False, None, "1.1", [], {}, 0, 0.49999, 2.00001, -1,
                      float("nan"), float("inf"), -float("inf"), 10 ** 400),
            "gain_db": (True, False, None, "-3", [], {}, -24.00001, 12.00001,
                        float("nan"), float("inf"), -float("inf"), 10 ** 400),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(parameter=name, value=repr(value)):
                    self.save({name: value})
                    with self.assertRaises(EditorError):
                        validate_project(self.project)

    def test_gain_preserves_stereo_length_and_untouched_sentences_without_ffmpeg(self):
        original_hash = digest(self.audio)
        gain_db = -6.020599913279624
        self.save({"gain_db": gain_db})
        with patch.dict(os.environ, {"PATH": ""}), patch("subprocess.run") as runner:
            report = render_project(self.project, self.root / "gain")
            runner.assert_not_called()
        params, result = read_pcm(self.root / "gain" / "audio.wav")
        self.assertEqual((params.nchannels, params.sampwidth, params.framerate), (2, 2, self.rate))
        self.assertEqual(params.nframes, len(self.pcm) // 4)
        self.assertEqual(report["total_frames"], params.nframes)
        start = self.lead_frames * 4
        end = (self.lead_frames + self.speech_frames) * 4
        self.assertEqual(result[:start], self.pcm[:start])
        self.assertEqual(result[end:], self.pcm[end:])
        before, after = samples(self.pcm[start:end]), samples(result[start:end])
        ratio = 10 ** (gain_db / 20)
        self.assertLessEqual(max(abs(actual - expected * ratio) for expected, actual in zip(before, after)), 1)
        self.assertNotEqual(result[start:end], self.pcm[start:end])
        self.assert_original_untouched(original_hash)

    def test_positive_gain_rejects_clipping_and_cleans_render_and_comparison(self):
        values = samples(self.pcm)
        values[2 * self.lead_frames] = 31000
        values[2 * self.lead_frames + 1] = -31000
        write_pcm(self.audio, struct.pack("<" + "h" * len(values), *values))
        original_hash = digest(self.audio)
        self.save({"gain_db": 12})
        for name, operation in (
            ("clipped-render", lambda target: render_project(self.project, target)),
            ("clipped-compare", lambda target: compare_sentence(self.project, "S002", target)),
        ):
            with self.subTest(operation=name):
                destination = self.root / name
                with self.assertRaises(EditorError) as error:
                    operation(destination)
                self.assertEqual(error.exception.code, "clipping")
                self.assert_no_output(destination)
        self.assert_original_untouched(original_hash)

    @unittest.skipUnless(FFMPEG_AVAILABLE, "FFmpeg is required for tempo integration tests")
    def test_speed_bounds_change_duration_without_transposing_test_tone(self):
        original_hash = digest(self.audio)
        for index, speed in enumerate((0.5, 1.25, 2.0)):
            with self.subTest(speed=speed):
                self.save({"speed": speed})
                destination = self.root / f"speed-{index}"
                render_project(self.project, destination)
                timeline = json.loads((destination / "timeline.json").read_text())
                speech = {s["sentence_id"]: s for s in timeline["segments"] if s["kind"] == "speech"}
                start, end = speech["S002"]["output_start_frame"], speech["S002"]["output_end_frame"]
                count = end - start
                self.assertLess(abs(count - self.speech_frames / speed), self.rate * 0.12)
                params, pcm = read_pcm(destination / "audio.wav")
                self.assertEqual(params.nframes, timeline["total_frames"])
                self.assertEqual(pcm[:start * 4], self.pcm[:self.lead_frames * 4])
                self.assertEqual(pcm[end * 4:], self.pcm[(self.lead_frames + self.speech_frames) * 4:])
                self.assertEqual(speech["S003"]["output_start_frame"], end)
                self.assertEqual(speech["S002"]["effects"]["speed"], speed)
                # Estimate a sustained tone's frequency from positive crossings
                # in the central 60%, away from algorithm boundary windows.
                signal = samples(pcm[start * 4:end * 4])[::2]
                lower, upper = len(signal) // 5, len(signal) * 4 // 5
                crossings = [i for i in range(lower + 1, upper) if signal[i - 1] <= 0 < signal[i]]
                self.assertGreater(len(crossings), 100)
                frequency = self.rate * (len(crossings) - 1) / (crossings[-1] - crossings[0])
                self.assertAlmostEqual(frequency, 440, delta=2)
        self.assert_original_untouched(original_hash)

    @unittest.skipUnless(FFMPEG_AVAILABLE, "FFmpeg is required for tempo integration tests")
    def test_speed_gain_and_pause_use_measured_context_and_ab_boundaries(self):
        self.plan["sentences"][1]["pause_after_frames"] = 160
        self.save({"speed": 1.25, "gain_db": -6.020599913279624, "pause_after_frames": 320})
        original_hash = digest(self.audio)
        destination = self.root / "combined"
        report = compare_sentence(self.project, "S002", destination, context=1, gap_ms=125)
        before_params, before = read_pcm(destination / "before.wav")
        after_params, after = read_pcm(destination / "after.wav")
        ab_params, ab = read_pcm(destination / "ab.wav")
        self.assertEqual(report["before_frames"], before_params.nframes)
        self.assertEqual(report["after_frames"], after_params.nframes)
        self.assertEqual(report["total_frames"], ab_params.nframes)
        self.assertEqual(report["b_start_frame"], before_params.nframes + 2000)
        self.assertEqual(report["b_end_frame"], ab_params.nframes)
        self.assertEqual(ab, before + bytes(2000 * 4) + after)
        segments = report["after_timeline"]["segments"]
        processed = next(s for s in segments if s["kind"] == "speech" and s["sentence_id"] == "S002")
        following = next(s for s in segments if s["kind"] == "speech" and s["sentence_id"] == "S003")
        end = processed["output_end_frame"]
        self.assertEqual(following["output_start_frame"], end + 320)
        self.assertEqual(after[end * 4:(end + 320) * 4], bytes(320 * 4))
        self.assertEqual(after[(end + 320) * 4:], self.pcm[(self.lead_frames + self.speech_frames) * 4:])
        reduced = samples(after[self.lead_frames * 4:end * 4])
        self.assertLessEqual(max(map(abs, reduced)), 3200)
        self.assert_original_untouched(original_hash)
        self.assertEqual(set(p.name for p in destination.iterdir()), {"before.wav", "after.wav", "ab.wav", "comparison.json"})

    def test_missing_ffmpeg_has_explicit_error_and_no_published_output(self):
        self.save({"speed": 1.25})
        destination = self.root / "missing-tool"
        with patch("ai_voice_editor.editing.shutil.which", return_value=None):
            with self.assertRaises(EditorError) as error:
                render_project(self.project, destination)
        self.assertEqual(error.exception.code, "ffmpeg_not_found")
        self.assert_no_output(destination)

    def test_ffmpeg_failure_and_timeout_are_bounded_and_clean_outputs(self):
        self.save({"speed": 1.25})
        original_hash = digest(self.audio)
        cases = (
            ("nonzero", "ffmpeg_failed", subprocess.CompletedProcess(["ffmpeg"], 1, b"", b"simulated failure")),
            ("timeout", "ffmpeg_timeout", subprocess.TimeoutExpired(["ffmpeg"], 60)),
        )
        for label, code, outcome in cases:
            with self.subTest(failure=label):
                destination = self.root / label
                options = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
                with patch("ai_voice_editor.editing.shutil.which", return_value="/test/ffmpeg"):
                    with patch("ai_voice_editor.editing.subprocess.run", **options) as runner:
                        with self.assertRaises(EditorError) as error:
                            render_project(self.project, destination)
                self.assertEqual(error.exception.code, code)
                self.assertGreater(runner.call_args.kwargs["timeout"], 0)
                self.assertLessEqual(runner.call_args.kwargs["timeout"], 60)
                self.assertFalse(runner.call_args.kwargs.get("shell", False))
                self.assert_no_output(destination)
        self.assert_original_untouched(original_hash)


if __name__ == "__main__":
    unittest.main()
