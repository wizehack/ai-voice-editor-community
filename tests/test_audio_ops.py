"""Standalone audio primitives: engineering checks, not speech approvals."""

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from ai_voice_editor import audio_ops
from ai_voice_editor.audio_ops import crossfade_audio, shift_pitch
from ai_voice_editor.editing import EditorError


def write_wav(path, values, rate=8000, channels=2, width=2):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(width)
        output.setframerate(rate)
        output.writeframes(struct.pack("<" + ("h" if width == 2 else "i") * len(values), *values))


def read_wav(path):
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        data = source.readframes(params.nframes)
    return params, data


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def has_rubberband():
    executable = shutil.which("ffmpeg")
    if not executable:
        return False
    try:
        result = subprocess.run([executable, "-hide_banner", "-h", "filter=rubberband"],
                                capture_output=True, text=True, timeout=10)
        return result.returncode == 0 and "Filter rubberband\n" in result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


RUBBERBAND_AVAILABLE = has_rubberband()


class AudioPrimitiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.left = self.root / "left.wav"
        self.right = self.root / "right.wav"
        self.left_values = [value for i in range(40) for value in (1000 + 11 * i, -2000 + 7 * i)]
        self.right_values = [value for i in range(48) for value in (-3000 + 13 * i, 4000 - 17 * i)]
        write_wav(self.left, self.left_values)
        write_wav(self.right, self.right_values)

    def assert_no_output(self, destination):
        self.assertFalse(destination.exists())
        self.assertEqual(list(destination.parent.glob(f".{destination.name}.tmp-*")), [])

    def test_pitch_identity_and_gain_only_do_not_invoke_ffmpeg(self):
        before = digest(self.left)
        with patch.dict(os.environ, {"PATH": ""}), patch("subprocess.run") as runner:
            identity = shift_pitch(self.left, self.root / "identity", 0)
            quieter = shift_pitch(self.left, self.root / "quieter", 0, gain_db=-6.020599913279624)
            runner.assert_not_called()
        self.assertEqual(read_wav(identity["files"]["audio"])[1], read_wav(self.left)[1])
        self.assertEqual(identity["backend"], "pcm_copy")
        self.assertEqual(quieter["backend"], "pcm_gain")
        parameters, data = read_wav(quieter["files"]["audio"])
        values = struct.unpack("<" + "h" * (len(data) // 2), data)
        self.assertEqual(parameters.nframes, 40)
        self.assertLessEqual(max(abs(a - b / 2) for a, b in zip(values, self.left_values)), 1)
        self.assertEqual(digest(self.left), before)

    def test_pitch_arguments_and_input_format_are_validated_before_output(self):
        cases = [
            {"semitones": value} for value in (True, None, "3", -6.1, 6.1, float("nan"), float("inf"), 10 ** 400)
        ] + [
            {"semitones": 0, "gain_db": value} for value in (True, "-3", -24.1, 0.1, float("nan"))
        ] + [
            {"semitones": 0, "timeout": value} for value in (True, 0, 601, float("inf"))
        ]
        for arguments in cases:
            with self.subTest(arguments=repr(arguments)):
                with self.assertRaises(EditorError) as error:
                    shift_pitch(self.left, self.root / "invalid", **arguments)
                self.assertEqual(error.exception.code, "invalid_argument")
                self.assert_no_output(self.root / "invalid")
        unsupported = self.root / "pcm32.wav"
        write_wav(unsupported, [100, -200], channels=1, width=4)
        with self.assertRaises(EditorError):
            shift_pitch(unsupported, self.root / "invalid", 0)
        empty = self.root / "empty.wav"
        write_wav(empty, [])
        with self.assertRaises(EditorError) as error:
            shift_pitch(empty, self.root / "empty-out", 0)
        self.assertEqual(error.exception.code, "invalid_audio")

    @unittest.skipUnless(RUBBERBAND_AVAILABLE, "FFmpeg rubberband required for pitch integration")
    def test_real_pitch_changes_test_tone_frequency_and_measures_duration(self):
        tone = self.root / "tone.wav"
        rate, count = 16000, 64000
        values = [round(5000 * math.sin(2 * math.pi * 440 * index / rate)) for index in range(count)]
        write_wav(tone, values, rate=rate, channels=1)
        before = digest(tone)
        report = shift_pitch(tone, self.root / "pitched", 3, gain_db=-3)
        params, data = read_wav(report["files"]["audio"])
        samples = struct.unpack("<" + "h" * params.nframes, data)
        lower, upper = len(samples) // 5, len(samples) * 4 // 5
        crossings = [i for i in range(lower + 1, upper) if samples[i - 1] <= 0 < samples[i]]
        self.assertGreater(len(crossings), 100)
        frequency = rate * (len(crossings) - 1) / (crossings[-1] - crossings[0])
        self.assertAlmostEqual(frequency, 440 * 2 ** (3 / 12), delta=3)
        self.assertLessEqual(abs(params.nframes - count), rate * 0.1)
        self.assertEqual(report["output_frames"], params.nframes)
        self.assertEqual(report["input_frames"], count)
        self.assertEqual(report["duration_policy"], "measured_without_trim_or_padding")
        self.assertTrue(report["formant_preservation_requested"])
        self.assertTrue(report["review_required"])
        self.assertEqual(set(p.name for p in (self.root / "pitched").iterdir()), {"audio.wav", "report.json"})
        self.assertEqual(digest(tone), before)

    def test_missing_ffmpeg_or_filter_has_explicit_error_and_no_output(self):
        with patch("ai_voice_editor.audio_ops.shutil.which", return_value=None):
            with self.assertRaises(EditorError) as error:
                shift_pitch(self.left, self.root / "missing-executable", 3)
        self.assertEqual(error.exception.code, "ffmpeg_not_found")
        self.assert_no_output(self.root / "missing-executable")
        missing_filter = subprocess.CompletedProcess(["ffmpeg"], 0, "Unknown filter 'rubberband'.\n", "")
        with patch("ai_voice_editor.audio_ops.shutil.which", return_value="/test/ffmpeg"):
            with patch("ai_voice_editor.audio_ops.subprocess.run", return_value=missing_filter):
                with self.assertRaises(EditorError) as error:
                    shift_pitch(self.left, self.root / "missing-filter", 3)
        self.assertEqual(error.exception.code, "ffmpeg_filter_missing")
        self.assert_no_output(self.root / "missing-filter")

    def test_pitch_process_failure_and_timeout_clean_all_temporary_outputs(self):
        original_hash = digest(self.left)
        cases = (("failed", "ffmpeg_failed"), ("timeout", "ffmpeg_timeout"))
        for label, expected in cases:
            with self.subTest(case=label):
                calls = []
                def fake_run(command, **kwargs):
                    calls.append((command, kwargs))
                    if "-h" in command:
                        return subprocess.CompletedProcess(command, 0, "Filter rubberband\n", "")
                    if label == "timeout":
                        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
                    kwargs["stderr"].write(b"fixture processing failure")
                    return subprocess.CompletedProcess(command, 2)
                with patch("ai_voice_editor.audio_ops.shutil.which", return_value="/test/ffmpeg"):
                    with patch("ai_voice_editor.audio_ops.subprocess.run", side_effect=fake_run):
                        with self.assertRaises(EditorError) as error:
                            shift_pitch(self.left, self.root / label, 3, timeout=0.5)
                self.assertEqual(error.exception.code, expected)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[-1][1]["timeout"], 0.5)
                self.assertFalse(calls[-1][1].get("shell", False))
                self.assert_no_output(self.root / label)
        self.assertEqual(digest(self.left), original_hash)

    def test_float_pitch_output_rejects_clipping_nonfinite_and_size_cap(self):
        for label, sample, expected in (("clipping", 1.1, "clipping"),
                                        ("nonfinite", float("nan"), "invalid_audio"),
                                        ("cap", 0.0, "output_too_large")):
            with self.subTest(case=label):
                def fake_run(command, **kwargs):
                    if "-h" in command:
                        return subprocess.CompletedProcess(command, 0, "Filter rubberband\n", "")
                    if label == "cap":
                        size = int(command[command.index("-fs") + 1])
                        Path(command[-1]).write_bytes(bytes(size))
                    else:
                        Path(command[-1]).write_bytes(struct.pack("<" + "f" * 80, *([sample] * 80)))
                    return subprocess.CompletedProcess(command, 0)
                with patch("ai_voice_editor.audio_ops.shutil.which", return_value="/test/ffmpeg"):
                    with patch("ai_voice_editor.audio_ops.subprocess.run", side_effect=fake_run):
                        with self.assertRaises(EditorError) as error:
                            shift_pitch(self.left, self.root / label, 3)
                self.assertEqual(error.exception.code, expected)
                self.assert_no_output(self.root / label)

    def test_crossfade_linear_mix_preserves_prefix_suffix_and_exact_length(self):
        left_hash, right_hash = digest(self.left), digest(self.right)
        report = crossfade_audio(self.left, self.right, self.root / "joined", 2)
        params, data = read_wav(report["files"]["audio"])
        overlap, prefix = 16, 24
        self.assertEqual((report["overlap_frames"], report["total_frames"], params.nframes), (16, 72, 72))
        left_pcm, right_pcm = read_wav(self.left)[1], read_wav(self.right)[1]
        self.assertEqual(data[:prefix * 4], left_pcm[:prefix * 4])
        self.assertEqual(data[40 * 4:], right_pcm[overlap * 4:])
        mixed = struct.unpack("<" + "h" * (overlap * 2), data[prefix * 4:40 * 4])
        for index in range(overlap):
            for channel in range(2):
                a = self.left_values[(prefix + index) * 2 + channel]
                b = self.right_values[index * 2 + channel]
                expected = round(Fraction(a * (overlap - 1 - index) + b * index, overlap - 1))
                self.assertEqual(mixed[index * 2 + channel], expected)
        self.assertEqual(mixed[:2], tuple(self.left_values[prefix * 2:prefix * 2 + 2]))
        self.assertEqual(mixed[-2:], tuple(self.right_values[(overlap - 1) * 2:overlap * 2]))
        mapping = json.loads(Path(report["files"]["join_map"]).read_text())
        self.assertEqual(mapping["timeline_kind"], "standalone_join_map")
        self.assertEqual([s["kind"] for s in mapping["segments"]], ["copy", "crossfade", "copy"])
        self.assertEqual(mapping["segments"][1]["output_start_frame"], prefix)
        self.assertEqual(mapping["segments"][1]["output_end_frame"], 40)
        self.assertTrue(report["review_required"])
        self.assertEqual((digest(self.left), digest(self.right)), (left_hash, right_hash))

    def test_crossfade_whole_input_overlap_and_extreme_pcm_stay_in_range(self):
        write_wav(self.left, [-32768, 32767] * 8)
        write_wav(self.right, [32767, -32768] * 8)
        report = crossfade_audio(self.left, self.right, self.root / "full-overlap", 1)
        params, data = read_wav(report["files"]["audio"])
        self.assertEqual(params.nframes, 8)
        values = struct.unpack("<" + "h" * 16, data)
        self.assertEqual(values[:2], (-32768, 32767))
        self.assertEqual(values[-2:], (32767, -32768))
        self.assertTrue(all(-32768 <= value <= 32767 for value in values))
        mapping = json.loads(Path(report["files"]["join_map"]).read_text())
        self.assertEqual(len(mapping["segments"]), 1)

    def test_crossfade_frame_rounding_uses_sample_rate_once(self):
        write_wav(self.left, [1000] * 1000, rate=44100, channels=1)
        write_wav(self.right, [-1000] * 1200, rate=44100, channels=1)
        report = crossfade_audio(self.left, self.right, self.root / "rounded", 6)
        self.assertEqual(report["overlap_frames"], 265)
        self.assertEqual(report["total_frames"], 1935)
        self.assertEqual(read_wav(report["files"]["audio"])[0].nframes, 1935)

    def test_crossfade_rejects_invalid_overlap_mismatched_format_and_existing_output(self):
        for overlap in (True, None, "2", 0, -1, 251, 1.5, 250):
            with self.subTest(overlap=overlap):
                with self.assertRaises(EditorError) as error:
                    crossfade_audio(self.left, self.right, self.root / "bad-join", overlap)
                self.assertEqual(error.exception.code, "invalid_argument")
                self.assert_no_output(self.root / "bad-join")
        write_wav(self.right, self.right_values, rate=16000)
        with self.assertRaises(EditorError) as error:
            crossfade_audio(self.left, self.right, self.root / "bad-format", 1)
        self.assertEqual(error.exception.code, "format_mismatch")
        destination = self.root / "existing"
        destination.mkdir()
        sentinel = destination / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(EditorError) as error:
            shift_pitch(self.left, destination, 0)
        self.assertEqual(error.exception.code, "output_exists")
        self.assertEqual(sentinel.read_text(), "keep")

    def test_source_change_before_publication_blocks_completed_output(self):
        original_verify = audio_ops._verify_output
        def changing_verify(*args, **kwargs):
            result = original_verify(*args, **kwargs)
            write_wav(self.left, [2222] * 80)
            return result
        with patch("ai_voice_editor.audio_ops._verify_output", side_effect=changing_verify):
            with self.assertRaises(EditorError) as error:
                shift_pitch(self.left, self.root / "changed", 0)
        self.assertEqual(error.exception.code, "source_changed")
        self.assert_no_output(self.root / "changed")


if __name__ == "__main__":
    unittest.main()
