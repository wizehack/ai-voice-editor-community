"""Frame-exact integration and failure-contract tests for PCM narration edits.

Fixtures are tiny, deterministic non-speech sample patterns. They are not
listening-quality tests and do not use user recordings or generated music.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

import ai_voice_editor.editing as editing
from ai_voice_editor.editing import (
    EditorError,
    compare_sentence,
    inspect_audio,
    render_project,
    validate_project,
)


def pcm_bytes(frames, channels=2, sample_width=2):
    values = [sample for frame in frames for sample in frame]
    if any(len(frame) != channels for frame in frames):
        raise ValueError("Fixture channel count mismatch")
    code = "h" if sample_width == 2 else "i"
    return struct.pack("<" + code * len(values), *values)


def write_wave(path, data, *, rate=8000, channels=2, sample_width=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(sample_width)
        output.setframerate(rate)
        output.writeframes(data)


def read_wave(path):
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        return params, source.readframes(params.nframes)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EditingContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        self.original = self.root / "audio" / "original.wav"
        self.replacement = self.root / "audio" / "replacement.wav"
        self.original_pcm = pcm_bytes([(n, -n) for n in range(101, 113)])
        self.replacement_pcm = pcm_bytes([(n, -n) for n in range(201, 207)])
        write_wave(self.original, self.original_pcm)
        write_wave(self.replacement, self.replacement_pcm)
        self.project = self.root / "project.json"
        self.plan = {
            "schema_version": 1,
            "audio_format": {"sample_rate": 8000, "channels": 2, "sample_width": 2},
            "sentences": [
                {"id": "S001", "source": {"path": "audio/original.wav", "start_frame": 0, "end_frame": 4}, "pause_after_frames": 2},
                {"id": "S002", "source": {"path": "audio/original.wav", "start_frame": 4, "end_frame": 8}, "pause_after_frames": 3,
                 "edit": {"replacement": {"path": "audio/replacement.wav", "start_frame": 1, "end_frame": 4}, "pause_after_frames": 5}},
                {"id": "S003", "source": {"path": "audio/original.wav", "start_frame": 8, "end_frame": 12}, "pause_after_frames": 1},
            ],
        }
        self.save_plan()

    def save_plan(self, plan=None):
        self.project.write_text(json.dumps(self.plan if plan is None else plan), encoding="utf-8")

    def expected_baseline(self):
        return self.original_pcm[:16] + bytes(8) + self.original_pcm[16:32] + bytes(12) + self.original_pcm[32:48] + bytes(4)

    def expected_edited(self):
        return self.original_pcm[:16] + bytes(8) + self.replacement_pcm[4:16] + bytes(20) + self.original_pcm[32:48] + bytes(4)

    def assert_success(self, report):
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["status"], "ok")

    def test_inspect_reports_pcm_format_and_frame_count(self):
        result = inspect_audio(self.original)
        self.assert_success(result)
        self.assertEqual(result["duration_frames"], 12)
        for name, expected in self.plan["audio_format"].items():
            self.assertEqual(result["audio_format"][name], expected)

    def test_validate_reports_original_and_edited_lengths(self):
        result = validate_project(self.project)
        self.assert_success(result)
        self.assertEqual(result["sentence_count"], 3)
        self.assertEqual(result["baseline_frames"], 18)
        self.assertEqual(result["edited_frames"], 19)

    def test_baseline_preserves_all_samples_and_original_pauses(self):
        hashes = {p: digest(p) for p in (self.original, self.replacement)}
        out = self.root / "baseline"
        result = render_project(self.project, out, mode="baseline")
        self.assert_success(result)
        self.assertEqual(result["total_frames"], 18)
        params, data = read_wave(out / "audio.wav")
        self.assertEqual((params.nchannels, params.sampwidth, params.framerate, params.nframes), (2, 2, 8000, 18))
        self.assertEqual(data, self.expected_baseline())
        self.assertEqual(hashes, {p: digest(p) for p in hashes})

    def test_replacement_preserves_stereo_boundaries_and_updates_timeline(self):
        hashes = {p: digest(p) for p in (self.original, self.replacement)}
        out = self.root / "edited"
        result = render_project(self.project, out)
        self.assert_success(result)
        self.assertEqual(result["total_frames"], 19)
        params, data = read_wave(out / "audio.wav")
        self.assertEqual(params.nframes, 19)
        self.assertEqual(data, self.expected_edited())
        self.assertEqual(data[:4], self.original_pcm[:4])
        self.assertEqual(data[17 * 4:18 * 4], self.original_pcm[-4:])
        self.assertEqual(hashes, {p: digest(p) for p in hashes})
        timeline = json.loads((out / "timeline.json").read_text())
        speech = {item["sentence_id"]: item for item in timeline["segments"] if item["kind"] == "speech"}
        self.assertEqual((speech["S002"]["source_start_frame"], speech["S002"]["source_end_frame"]), (1, 4))
        self.assertEqual((speech["S002"]["output_start_frame"], speech["S002"]["output_end_frame"]), (6, 9))
        self.assertEqual((speech["S003"]["output_start_frame"], speech["S003"]["output_end_frame"]), (14, 18))
        self.assertEqual(json.loads((out / "report.json").read_text())["total_frames"], 19)

    def test_pause_only_edit_preserves_speech_pcm(self):
        self.plan["sentences"][1]["edit"] = {"pause_after_frames": 0}
        self.save_plan()
        out = self.root / "pause-only"
        result = render_project(self.project, out)
        expected = self.original_pcm[:16] + bytes(8) + self.original_pcm[16:] + bytes(4)
        self.assertEqual(result["total_frames"], 15)
        self.assertEqual(read_wave(out / "audio.wav")[1], expected)

    def test_comparison_contains_context_and_exact_ab_boundaries(self):
        out = self.root / "comparison"
        result = compare_sentence(self.project, "S002", out, context=1, gap_ms=5)
        self.assert_success(result)
        self.assertEqual(result["sentence_ids"], ["S001", "S002", "S003"])
        self.assertEqual((result["before_frames"], result["after_frames"], result["gap_frames"]), (18, 19, 40))
        self.assertEqual((result["a_start_frame"], result["a_end_frame"], result["b_start_frame"], result["b_end_frame"]), (0, 18, 58, 77))
        before = read_wave(out / "before.wav")[1]
        after = read_wave(out / "after.wav")[1]
        self.assertEqual(before, self.expected_baseline())
        self.assertEqual(after, self.expected_edited())
        self.assertEqual(read_wave(out / "ab.wav")[1], before + bytes(40 * 4) + after)
        saved = json.loads((out / "comparison.json").read_text())
        self.assertEqual(saved["b_start_frame"], 58)

    def test_context_is_clamped_and_zero_gap_is_supported(self):
        for index, target in enumerate(("S001", "S003")):
            with self.subTest(target=target):
                result = compare_sentence(self.project, target, self.root / f"edge-{index}", context=5, gap_ms=0)
                self.assertEqual(result["sentence_ids"], ["S001", "S002", "S003"])
                self.assertEqual(result["b_start_frame"], result["a_end_frame"])
        out = self.root / "target-only"
        result = compare_sentence(self.project, "S002", out, context=0, gap_ms=0)
        self.assertEqual(result["sentence_ids"], ["S002"])
        self.assertEqual((result["before_frames"], result["after_frames"]), (7, 8))

    def test_incompatible_source_and_replacement_formats_are_rejected(self):
        cases = ((16000, 2, 2), (8000, 1, 2), (8000, 2, 4))
        for index, (rate, channels, width) in enumerate(cases):
            with self.subTest(rate=rate, channels=channels, sample_width=width):
                path = self.root / "audio" / f"wrong-{index}.wav"
                samples = [tuple([n] * channels) for n in range(12)]
                write_wave(path, pcm_bytes(samples, channels, width), rate=rate, channels=channels, sample_width=width)
                plan = copy.deepcopy(self.plan)
                plan["sentences"][1]["edit"]["replacement"]["path"] = f"audio/{path.name}"
                self.save_plan(plan)
                with self.assertRaises(EditorError):
                    validate_project(self.project)

    def test_strict_schema_integer_bounds_and_unique_ids(self):
        changes = [
            ("boolean schema", lambda p: p.update(schema_version=True)),
            ("boolean rate", lambda p: p["audio_format"].update(sample_rate=True)),
            ("boolean channel count", lambda p: p["audio_format"].update(channels=True)),
            ("boolean sample width", lambda p: p["audio_format"].update(sample_width=True)),
            ("boolean start", lambda p: p["sentences"][0]["source"].update(start_frame=False)),
            ("negative start", lambda p: p["sentences"][0]["source"].update(start_frame=-1)),
            ("empty range", lambda p: p["sentences"][0]["source"].update(end_frame=0)),
            ("past end", lambda p: p["sentences"][0]["source"].update(end_frame=13)),
            ("fractional end", lambda p: p["sentences"][0]["source"].update(end_frame=3.5)),
            ("boolean pause", lambda p: p["sentences"][0].update(pause_after_frames=True)),
            ("negative pause", lambda p: p["sentences"][0].update(pause_after_frames=-1)),
            ("duplicate ID", lambda p: p["sentences"][1].update(id="S001")),
            ("invalid ID", lambda p: p["sentences"][0].update(id="../S001")),
            ("unknown root key", lambda p: p.update(tempo=1.2)),
            ("unknown source key", lambda p: p["sentences"][0]["source"].update(start_seconds=0)),
            ("unsupported edit", lambda p: p["sentences"][1]["edit"].update(pitch_semitones=1)),
            ("empty sentences", lambda p: p.update(sentences=[])),
            ("invalid edit shape", lambda p: p["sentences"][1].update(edit=[])),
        ]
        for label, change in changes:
            with self.subTest(case=label):
                plan = copy.deepcopy(self.plan)
                change(plan)
                self.save_plan(plan)
                with self.assertRaises(EditorError):
                    validate_project(self.project)

    def test_missing_and_malformed_inputs_have_editor_errors(self):
        for path in (self.root / "missing.wav", self.root / "bad.wav"):
            if path.name == "bad.wav":
                path.write_bytes(b"not a wave file")
            with self.subTest(path=path.name), self.assertRaises(EditorError):
                inspect_audio(path)
        with self.assertRaises(EditorError):
            validate_project(self.root / "missing.json")
        for data in ("{", "[]"):
            with self.subTest(project=data):
                self.project.write_text(data)
                with self.assertRaises(EditorError):
                    validate_project(self.project)
        plan = copy.deepcopy(self.plan)
        plan["sentences"][0]["source"]["path"] = "audio/missing.wav"
        self.save_plan(plan)
        with self.assertRaises(EditorError):
            validate_project(self.project)

    def test_resource_limits_are_checked_before_rendering(self):
        self.project.write_text(" " * (2 * 1024 * 1024) + "{}")
        with self.assertRaises(EditorError):
            validate_project(self.project)
        plan = copy.deepcopy(self.plan)
        plan["sentences"] = [
            {"id": f"S{index:05d}", "source": {"path": "audio/original.wav", "start_frame": 0, "end_frame": 1}}
            for index in range(10001)
        ]
        self.save_plan(plan)
        with self.assertRaises(EditorError):
            validate_project(self.project)
        plan = copy.deepcopy(self.plan)
        plan["sentences"][0]["pause_after_frames"] = 0xFFFFFFFF
        self.save_plan(plan)
        with self.assertRaises(EditorError):
            render_project(self.project, self.root / "too-large")
        self.assertFalse((self.root / "too-large").exists())

    def test_absolute_traversal_and_symlink_escape_are_rejected(self):
        outside = self.root.parent / "outside.wav"
        write_wave(outside, self.original_pcm)
        paths = [str(outside), "../outside.wav"]
        link = self.root / "audio" / "outside-link.wav"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            pass
        else:
            paths.append("audio/outside-link.wav")
        for source in paths:
            with self.subTest(path=source):
                plan = copy.deepcopy(self.plan)
                plan["sentences"][0]["source"]["path"] = source
                self.save_plan(plan)
                with self.assertRaises(EditorError):
                    validate_project(self.project)

    def test_existing_output_directory_and_file_are_untouched(self):
        directory = self.root / "existing"
        directory.mkdir()
        sentinel = directory / "keep.txt"
        sentinel.write_text("keep this exact content")
        occupied = self.root / "occupied"
        occupied.write_bytes(b"existing file")
        for out in (directory, occupied):
            with self.subTest(output=out.name):
                with self.assertRaises(EditorError):
                    render_project(self.project, out)
                with self.assertRaises(EditorError):
                    compare_sentence(self.project, "S002", out)
        self.assertEqual(sentinel.read_text(), "keep this exact content")
        self.assertEqual(list(directory.iterdir()), [sentinel])
        self.assertEqual(occupied.read_bytes(), b"existing file")

    def test_truncated_pcm_is_rejected_without_completed_output(self):
        self.original.write_bytes(self.original.read_bytes()[:-2])
        unchanged = digest(self.original)
        out = self.root / "truncated-result"
        with self.assertRaises(EditorError):
            render_project(self.project, out)
        self.assertFalse(out.exists())
        self.assertEqual(digest(self.original), unchanged)

    def test_source_mutation_during_output_is_detected(self):
        real_write = wave.Wave_write.writeframesraw
        mutated = False

        def write_then_mutate(writer, data):
            nonlocal mutated
            result = real_write(writer, data)
            if not mutated:
                with self.original.open("ab") as source:
                    source.write(b"\x00")
                mutated = True
            return result

        out = self.root / "source-changed"
        with patch("wave.Wave_write.writeframesraw", new=write_then_mutate):
            with self.assertRaises(EditorError):
                render_project(self.project, out)
        self.assertTrue(mutated, "Fault injection must happen during output")
        self.assertFalse(out.exists())

    def test_write_failure_does_not_publish_partial_output(self):
        hashes = {p: digest(p) for p in (self.original, self.replacement)}
        out = self.root / "write-failed"
        with patch("wave.Wave_write.writeframesraw", side_effect=OSError("simulated write failure")):
            with self.assertRaises(EditorError):
                render_project(self.project, out)
        self.assertFalse(out.exists())
        self.assertEqual(hashes, {p: digest(p) for p in hashes})

    def test_destination_created_at_publication_is_preserved(self):
        # Inject an external creation after validation/rendering, immediately
        # before publication. Even an empty destination must not be replaced.
        real_publish = editing._OutputDirectory.publish
        for with_sentinel in (False, True):
            with self.subTest(with_sentinel=with_sentinel):
                out = self.root / f"publication-race-{with_sentinel}"
                created_identity = []

                def externally_create_then_publish(transaction):
                    transaction.destination.mkdir()
                    identity = transaction.destination.stat()
                    created_identity.append((identity.st_dev, identity.st_ino))
                    if with_sentinel:
                        (transaction.destination / "external.keep").write_bytes(b"external owner")
                    return real_publish(transaction)

                with patch.object(editing._OutputDirectory, "publish", new=externally_create_then_publish):
                    with self.assertRaises(EditorError):
                        render_project(self.project, out)
                identity = out.stat()
                self.assertEqual(created_identity, [(identity.st_dev, identity.st_ino)])
                if with_sentinel:
                    self.assertEqual((out / "external.keep").read_bytes(), b"external owner")
                    self.assertEqual([p.name for p in out.iterdir()], ["external.keep"])
                else:
                    self.assertEqual(list(out.iterdir()), [])

    def test_publication_failure_removes_only_owned_outputs(self):
        real_link = os.link
        for with_sentinel in (False, True):
            with self.subTest(with_sentinel=with_sentinel):
                out = self.root / f"publish-failure-{with_sentinel}"
                attempted = []

                def fail_second_link(source, target, *args, **kwargs):
                    attempted.append(Path(target).name)
                    if len(attempted) == 2:
                        if with_sentinel:
                            (Path(target).parent / "external.keep").write_bytes(b"external owner")
                        raise OSError("simulated publication failure")
                    return real_link(source, target, *args, **kwargs)

                with patch("ai_voice_editor.editing.os.link", side_effect=fail_second_link):
                    with self.assertRaises(EditorError):
                        render_project(self.project, out)
                self.assertEqual(len(attempted), 2)
                self.assertNotIn("report.json", attempted, "Completion manifest must be published last")
                self.assertFalse((out / "report.json").exists())
                if with_sentinel:
                    self.assertEqual([p.name for p in out.iterdir()], ["external.keep"])
                    self.assertEqual((out / "external.keep").read_bytes(), b"external owner")
                else:
                    self.assertFalse(out.exists())

    def test_invalid_comparison_controls_and_render_mode_are_rejected(self):
        cases = [
            {"sentence_id": "missing"},
            {"sentence_id": "S002", "context": -1},
            {"sentence_id": "S002", "context": 6},
            {"sentence_id": "S002", "context": True},
            {"sentence_id": "S002", "gap_ms": -1},
            {"sentence_id": "S002", "gap_ms": 10001},
            {"sentence_id": "S002", "gap_ms": True},
            {"sentence_id": "S002", "gap_ms": 0.5},
        ]
        for index, options in enumerate(cases):
            with self.subTest(options=options):
                out = self.root / f"bad-compare-{index}"
                with self.assertRaises(EditorError):
                    compare_sentence(self.project, output_dir=out, **options)
                self.assertFalse(out.exists())
        with self.assertRaises(EditorError):
            render_project(self.project, self.root / "bad-mode", mode="unknown")
        self.assertFalse((self.root / "bad-mode").exists())

    def test_25_minute_streaming_render_has_no_frame_drift(self):
        # A one-second non-speech impulse fixture repeated into a 25-minute file.
        # Reading only selected frames keeps this test's memory use small.
        frames = 8000
        source_pcm = struct.pack("<h", 321) + bytes((frames - 2) * 2) + struct.pack("<h", -654)
        long_source = self.root / "audio" / "long-source.wav"
        write_wave(long_source, source_pcm, rate=8000, channels=1)
        original_hash = digest(long_source)
        plan = {
            "schema_version": 1,
            "audio_format": {"sample_rate": 8000, "channels": 1, "sample_width": 2},
            "sentences": [
                {"id": f"S{index:04d}", "source": {"path": "audio/long-source.wav", "start_frame": 0, "end_frame": frames}}
                for index in range(1500)
            ],
        }
        self.save_plan(plan)
        out = self.root / "long-render"
        result = render_project(self.project, out)
        expected_frames = 25 * 60 * 8000
        self.assertEqual(result["total_frames"], expected_frames)
        with wave.open(str(out / "audio.wav"), "rb") as rendered:
            self.assertEqual(rendered.getnframes(), expected_frames)
            rendered.setpos(expected_frames - frames)
            self.assertEqual(rendered.readframes(1), struct.pack("<h", 321))
            rendered.setpos(expected_frames - 1)
            self.assertEqual(rendered.readframes(1), struct.pack("<h", -654))
        timeline = json.loads((out / "timeline.json").read_text())
        speech = [part for part in timeline["segments"] if part["kind"] == "speech"]
        self.assertEqual(len(speech), 1500)
        self.assertEqual(speech[-1]["output_start_frame"], expected_frames - frames)
        self.assertEqual(speech[-1]["output_end_frame"], expected_frames)
        self.assertEqual(digest(long_source), original_hash)


if __name__ == "__main__":
    unittest.main()
