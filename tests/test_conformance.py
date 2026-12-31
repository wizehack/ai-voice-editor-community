"""Picture conformance checks with colored test frames and synthetic PCM."""

import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from ai_voice_editor.conformance import conform_video
from ai_voice_editor.editing import EditorError, render_project


AVAILABLE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def run(*args):
    process = subprocess.run(list(map(str, args)), capture_output=True, text=True,
                             timeout=30, check=False)
    if process.returncode:
        raise AssertionError(process.stderr)
    return process.stdout


def write_wave(path, frames, frequency=440):
    samples = [round(1600 * math.sin(2 * math.pi * frequency * i / 8000)) for i in range(frames)]
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(struct.pack("<" + "h" * len(samples), *samples))


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decoded_frames(path):
    output = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                             "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                            capture_output=True, timeout=30, check=True).stdout
    size = 96 * 64 * 3
    assert len(output) % size == 0
    center = (32 * 96 + 48) * 3
    return [tuple(output[offset + center:offset + center + 3]) for offset in range(0, len(output), size)]


def color(rgb):
    red, green, blue = rgb
    if red > 150 and green > 150 and blue < 90:
        return "yellow"
    if red > 150 and green < 90 and blue < 90:
        return "red"
    if blue > 150 and red < 90 and green < 90:
        return "blue"
    if green > 70 and green > red * 1.5 and green > blue * 1.5:
        return "green"
    return str(rgb)


@unittest.skipUnless(AVAILABLE, "FFmpeg and FFprobe are required for video conformance")
class ConformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_temp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.fixture_temp.name) / "colored-baseline.mp4"
        run("ffmpeg", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "color=red:s=96x64:r=30:d=1",
            "-f", "lavfi", "-i", "color=yellow:s=96x64:r=30:d=0.5",
            "-f", "lavfi", "-i", "color=blue:s=96x64:r=30:d=1",
            "-f", "lavfi", "-i", "color=green:s=96x64:r=30:d=1",
            "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-crf", "18", "-preset", "ultrafast",
            "-bf", "0", "-threads", "1", "-pix_fmt", "yuv420p", cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.fixture_temp.cleanup()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source.wav"
        self.replacement = self.root / "replacement.wav"
        self.project = self.root / "project.json"
        write_wave(self.source, 24000)
        write_wave(self.replacement, 12800, 800)
        self.document = {
            "schema_version": 1,
            "audio_format": {"sample_rate": 8000, "channels": 1, "sample_width": 2},
            "sentences": [
                {"id": "S001", "source": {"path": "source.wav", "start_frame": 0, "end_frame": 8000},
                 "pause_after_frames": 4000},
                {"id": "S002", "source": {"path": "source.wav", "start_frame": 8000, "end_frame": 16000}},
                {"id": "S003", "source": {"path": "source.wav", "start_frame": 16000, "end_frame": 24000}},
            ],
        }

    def render(self, name="case"):
        self.project.write_text(json.dumps(self.document))
        baseline = render_project(self.project, self.root / (name + "-baseline"), mode="baseline")
        edited = render_project(self.project, self.root / (name + "-edited"))
        return baseline, edited

    def assert_no_output(self, path):
        self.assertFalse(path.exists())
        self.assertEqual(list(path.parent.glob(f".{path.name}.tmp-*")), [])

    def test_measured_speed_replacement_hold_and_deleted_pause_move_picture_boundaries(self):
        self.document["sentences"][0]["edit"] = {
            "replacement": {"path": "replacement.wav", "start_frame": 0, "end_frame": 12800},
            "pause_after_frames": 0,
        }
        self.document["sentences"][1]["edit"] = {"speed": 0.8, "pause_after_frames": 3200}
        baseline, edited = self.render()
        sources = [self.video, Path(edited["files"]["audio"]), Path(baseline["files"]["timeline"]),
                   Path(edited["files"]["timeline"])]
        hashes = {path: hash_file(path) for path in sources}
        # The final cue ends at the audio's rounded millisecond; cumulative
        # ceiling gives picture enough duration to carry that final cue.
        duration_ms = round(edited["total_frames"] * 1000 / 8000)
        seconds, milliseconds = divmod(duration_ms, 1000)
        captions = self.root / "captions.srt"
        captions.write_text(f"1\n00:00:00,000 --> 00:00:{seconds:02d},{milliseconds:03d}\n시험 자막\n")
        report = conform_video(self.video, edited["files"]["audio"], baseline["files"]["timeline"],
                               edited["files"]["timeline"], self.root / "conformed", subtitles_path=captions)
        mapping = json.loads(Path(report["files"]["conformance"]).read_text())
        pixels = decoded_frames(report["files"]["video"])
        self.assertEqual(len(pixels), report["video_frames"])
        self.assertEqual(report["frozen_interval_count"], 1)
        self.assertEqual(report["deleted_pause_count"], 1)
        self.assertEqual(report["mux_checks"]["subtitle_count"], 1)
        self.assertTrue(report["mux_checks"]["decode_verified"])
        self.assertFalse(mapping["audio_trimmed_or_padded"])
        self.assertEqual(mapping["settings"]["crf"], 18)
        self.assertEqual(mapping["settings"]["frame_quantization"], "ceil_cumulative_audio_boundaries")
        by_id = {(p["sentence_id"], p["kind"]): p for p in mapping["segments"]}
        expected = {("S001", "speech"): "red", ("S002", "speech"): "blue",
                    ("S002", "pause"): "blue", ("S003", "speech"): "green"}
        for key, wanted in expected.items():
            with self.subTest(segment=key):
                segment = by_id[key]
                first, last = segment["output_video_start_frame"], segment["output_video_end_frame"]
                self.assertEqual({color(p) for p in pixels[first:last]}, {wanted})
        blue_end = by_id[("S002", "speech")]["output_video_end_frame"]
        hold_end = by_id[("S002", "pause")]["output_video_end_frame"]
        self.assertEqual(by_id[("S003", "speech")]["output_video_start_frame"], hold_end)
        held = pixels[blue_end:hold_end]
        self.assertTrue(held)
        self.assertLessEqual(max(max(abs(a - b) for a, b in zip(pixels[blue_end - 1], pixel)) for pixel in held), 4)
        self.assertNotIn("yellow", [color(p) for p in pixels])
        self.assertGreaterEqual(mapping["end_quantization_error_seconds"], 0)
        self.assertLess(mapping["end_quantization_error_seconds"], 1 / 30)
        self.assertEqual({path: hash_file(path) for path in sources}, hashes)
        self.assertEqual(set(p.name for p in (self.root / "conformed").iterdir()),
                         {"video.mp4", "conformance.json", "report.json"})

    def test_existing_pause_uses_its_own_picture_interval(self):
        self.document["sentences"][0]["edit"] = {"pause_after_frames": 8000}
        baseline, edited = self.render()
        report = conform_video(self.video, edited["files"]["audio"], baseline["files"]["timeline"],
                               edited["files"]["timeline"], self.root / "longer-existing-pause")
        colors = [color(pixel) for pixel in decoded_frames(report["files"]["video"])]
        self.assertEqual(colors, ["red"] * 30 + ["yellow"] * 30 + ["blue"] * 30 + ["green"] * 30)
        self.assertEqual(report["frozen_interval_count"], 0)
        self.assertEqual(report["video_frames"], 120)

    def test_inserted_pause_holds_the_last_changing_picture_frame(self):
        # Each frame has a distinct grey level. A first-frame freeze, black
        # filler or replayed speech picture cannot pass this last-frame check.
        moving = self.root / "changing-picture.mp4"
        frames = b"".join(bytes([20 + index * 2]) * (96 * 64 * 3) for index in range(105))
        process = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "96x64", "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-crf", "18", "-preset", "ultrafast", "-bf", "0", "-threads", "1",
            "-pix_fmt", "yuv420p", str(moving),
        ], input=frames, capture_output=True, timeout=30, check=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.document["sentences"][1]["edit"] = {"pause_after_frames": 3200}
        baseline, edited = self.render()
        report = conform_video(moving, edited["files"]["audio"], baseline["files"]["timeline"],
                               edited["files"]["timeline"], self.root / "exact-frame-hold")
        mapping = json.loads(Path(report["files"]["conformance"]).read_text())
        pixels = decoded_frames(report["files"]["video"])
        hold = mapping["frozen_intervals"][0]
        first, last = hold["output_video_start_frame"], hold["output_video_end_frame"]
        self.assertEqual((first, last), (75, 87))
        self.assertGreater(pixels[first - 1][0] - pixels[first - 30][0], 40)
        self.assertTrue(all(max(abs(a - b) for a, b in zip(pixel, pixels[first - 1])) <= 3
                            for pixel in pixels[first:last]))
        self.assertGreater(pixels[last + 10][0], pixels[first - 1][0] + 15)

    def test_cumulative_frame_rounding_does_not_round_each_duration_independently(self):
        self.document["sentences"] = [
            {"id": f"S{i:03d}", "source": {"path": "source.wav", "start_frame": i * 1001,
                                           "end_frame": (i + 1) * 1001}}
            for i in range(12)
        ]
        baseline, edited = self.render()
        picture = self.root / "forty-six-frames.mp4"
        run("ffmpeg", "-nostdin", "-v", "error", "-i", self.video,
            "-map", "0:v:0", "-frames:v", "46", "-c:v", "copy", picture)
        report = conform_video(picture, edited["files"]["audio"], baseline["files"]["timeline"],
                               edited["files"]["timeline"], self.root / "rounded")
        mapping = json.loads(Path(report["files"]["conformance"]).read_text())
        # Twelve 0.125125-second segments need 46 cumulative frames; rounding
        # each segment up separately would incorrectly create 48 frames.
        self.assertEqual(report["video_frames"], 46)
        self.assertNotEqual(report["video_frames"], 48)
        self.assertEqual(len(decoded_frames(report["files"]["video"])), 46)
        self.assertTrue(all(0 <= segment["end_quantization_error_seconds"] < 1 / 30
                            for segment in mapping["segments"]))

    def test_project_source_order_and_audio_hash_mismatch_are_rejected(self):
        baseline, edited = self.render()
        baseline_path, edited_path = Path(baseline["files"]["timeline"]), Path(edited["files"]["timeline"])
        original = json.loads(edited_path.read_text())
        variants = []
        wrong_project = copy.deepcopy(original)
        wrong_project["project_sha256"] = "0" * 64
        variants.append(("project", wrong_project))
        wrong_source = copy.deepcopy(original)
        wrong_source["source_files"]["source.wav"]["sha256"] = "f" * 64
        variants.append(("source", wrong_source))
        reordered = copy.deepcopy(original)
        # Swap the final two complete one-second speech identities while
        # keeping structurally valid, continuous output coordinates.
        last_two = [s for s in reordered["segments"] if s["kind"] == "speech"][-2:]
        identity_keys = ("sentence_id", "source_start_frame", "source_end_frame",
                         "original_start_frame", "original_end_frame")
        first_identity = {key: last_two[0][key] for key in identity_keys}
        second_identity = {key: last_two[1][key] for key in identity_keys}
        last_two[0].update(second_identity)
        last_two[1].update(first_identity)
        variants.append(("order", reordered))
        for name, data in variants:
            with self.subTest(mismatch=name):
                modified = self.root / (name + ".json")
                modified.write_text(json.dumps(data))
                destination = self.root / (name + "-output")
                with self.assertRaises(EditorError) as error:
                    conform_video(self.video, edited["files"]["audio"], baseline_path, modified, destination)
                self.assertEqual(error.exception.code, "timeline_mismatch")
                self.assert_no_output(destination)
        other_audio = self.root / "wrong-audio.wav"
        write_wave(other_audio, original["total_frames"], frequency=550)
        with self.assertRaises(EditorError) as error:
            conform_video(self.video, other_audio, baseline_path, edited_path, self.root / "bad-audio")
        self.assertEqual(error.exception.code, "audio_timeline_mismatch")
        self.assert_no_output(self.root / "bad-audio")

    def test_video_duration_mismatch_and_zero_frame_speech_fail_without_output(self):
        baseline, edited = self.render()
        short_picture = self.root / "short-picture.mp4"
        run("ffmpeg", "-nostdin", "-v", "error", "-i", self.video,
            "-map", "0:v:0", "-frames:v", "30", "-c:v", "copy", short_picture)
        with self.assertRaises(EditorError) as error:
            conform_video(short_picture, edited["files"]["audio"], baseline["files"]["timeline"],
                          edited["files"]["timeline"], self.root / "wrong-duration")
        self.assertEqual(error.exception.code, "video_timeline_mismatch")
        tiny = self.root / "tiny.wav"
        write_wave(tiny, 1)
        for sentence in self.document["sentences"][:2]:
            sentence["edit"] = {"replacement": {"path": "tiny.wav", "start_frame": 0, "end_frame": 1},
                                "pause_after_frames": 0}
        tiny_baseline, tiny_edited = self.render("tiny")
        destination = self.root / "zero-frame"
        with self.assertRaises(EditorError) as error:
            conform_video(self.video, tiny_edited["files"]["audio"], tiny_baseline["files"]["timeline"],
                          tiny_edited["files"]["timeline"], destination)
        self.assertEqual(error.exception.code, "segment_too_short")
        self.assert_no_output(destination)

    def test_zero_frame_pause_is_reported_and_total_picture_duration_is_bounded(self):
        plus_one = self.root / "plus-one.wav"
        write_wave(plus_one, 8001)
        self.document["sentences"][0]["edit"] = {
            "replacement": {"path": "plus-one.wav", "start_frame": 0, "end_frame": 8001},
            "pause_after_frames": 1,
        }
        baseline, edited = self.render()
        report = conform_video(self.video, edited["files"]["audio"], baseline["files"]["timeline"],
                               edited["files"]["timeline"], self.root / "tiny-pause")
        mapping = json.loads(Path(report["files"]["conformance"]).read_text())
        self.assertTrue(report["warnings"])
        pause = next(s for s in mapping["segments"] if s["kind"] == "pause")
        self.assertEqual((pause["action"], pause["video_frame_count"]), ("drop_quantized_pause", 0))
        self.assertEqual(report["video_frames"], 91)
        self.assertLess(report["video_duration_seconds"] - report["audio_duration_seconds"], 1 / 30)

    def test_segment_limit_processing_budget_and_encoder_failure_leave_no_completion(self):
        baseline, edited = self.render()
        arguments = (self.video, edited["files"]["audio"], baseline["files"]["timeline"],
                     edited["files"]["timeline"])
        for name, target, options, expected in (
            ("limit", "ai_voice_editor.conformance.MAX_SEGMENTS", {"new": 2}, "too_many_segments"),
            ("budget", "ai_voice_editor.conformance.time.monotonic", {"side_effect": [0, 200]}, "conform_timeout"),
            ("encode", "ai_voice_editor.conformance._encode_chunk",
             {"side_effect": EditorError("simulated encoder failure", "ffmpeg_failed")}, "ffmpeg_failed"),
        ):
            with self.subTest(failure=name):
                destination = self.root / name
                with patch(target, **options):
                    with self.assertRaises(EditorError) as error:
                        conform_video(*arguments, destination)
                self.assertEqual(error.exception.code, expected)
                self.assert_no_output(destination)


if __name__ == "__main__":
    unittest.main()
