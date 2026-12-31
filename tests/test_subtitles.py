"""Subtitle timing and preservation checks, including long frame timelines."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ai_voice_editor.editing import EditorError
from ai_voice_editor import subtitles
from ai_voice_editor.subtitles import read_srt, read_timeline, retime_subtitles, write_subtitles


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timeline_pair(lengths, original_pauses=None, edited_lengths=None, edited_pauses=None,
                  replacement_ids=(), rate=8000):
    count = len(lengths)
    original_pauses = original_pauses or [0] * count
    edited_lengths = edited_lengths or lengths
    edited_pauses = edited_pauses if edited_pauses is not None else original_pauses
    audio_format = {"sample_rate": rate, "channels": 1, "sample_width": 2}
    sources = {"original.wav": {"duration_frames": sum(lengths), "audio_format": audio_format,
                                 "sha256": "a" * 64}}
    for index in replacement_ids:
        sources[f"replacement-{index}.wav"] = {
            "duration_frames": edited_lengths[index], "audio_format": audio_format,
            "sha256": hashlib.sha256(f"replacement{index}".encode()).hexdigest(),
        }
    result = []
    for mode in ("baseline", "edited"):
        cursor, original_cursor, segments = 0, 0, []
        for index, length in enumerate(lengths):
            replacement = mode == "edited" and index in replacement_ids
            duration = edited_lengths[index] if mode == "edited" else length
            sentence_id = f"S{index + 1:04d}"
            segment = {
                "sentence_id": sentence_id, "kind": "speech",
                "source_role": "replacement" if replacement else "original",
                "source_path": f"replacement-{index}.wav" if replacement else "original.wav",
                "source_start_frame": 0 if replacement else original_cursor,
                "source_end_frame": duration if replacement else original_cursor + length,
                "output_start_frame": cursor, "output_end_frame": cursor + duration,
                "original_source_path": "original.wav", "original_start_frame": original_cursor,
                "original_end_frame": original_cursor + length,
            }
            if mode == "edited" and duration != length and not replacement:
                segment["effects"] = {"speed": length / duration, "gain_db": 0.0}
            segments.append(segment)
            cursor += duration
            original_cursor += length
            pause = edited_pauses[index] if mode == "edited" else original_pauses[index]
            if pause:
                segments.append({"sentence_id": sentence_id, "kind": "pause",
                                 "output_start_frame": cursor, "output_end_frame": cursor + pause})
                cursor += pause
        result.append({"schema_version": 1, "status": "ok", "mode": mode,
                       "audio_format": audio_format, "total_frames": cursor,
                       "segments": segments, "source_files": copy.deepcopy(sources),
                       "audio_sha256": ("b" if mode == "baseline" else "c") * 64,
                       "project_sha256": "d" * 64})
    return result


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.before = self.root / "baseline.json"
        self.after = self.root / "edited.json"
        self.captions = self.root / "captions.json"
        self.input_srt = self.root / "input.srt"
        self.pair = timeline_pair([8000, 16000, 8000], original_pauses=[0, 1600, 0],
                                  edited_lengths=[10000, 16000, 8000], edited_pauses=[3200, 800, 0])
        self.save_pair()
        self.caption_values = ["첫 문장입니다.", "둘째 문장입니다.\n다음 줄도 보존합니다.", "마지막 문장입니다."]
        self.save_captions(self.caption_values)

    def save_pair(self):
        for path, document in zip((self.before, self.after), self.pair):
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    def save_captions(self, values):
        document = {"schema_version": 1, "captions": [
            {"sentence_id": f"S{index:04d}", "text": text} for index, text in enumerate(values, 1)
        ]}
        self.captions.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        return document

    def assert_absent(self, destination):
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(f".{destination.name}.tmp-*")), [])

    def baseline_subtitles(self):
        report = write_subtitles(self.before, self.captions, self.root / "source-subtitles")
        return Path(report["files"]["subtitles"])

    def test_generation_uses_actual_speech_bounds_and_preserves_korean_and_inputs(self):
        document = json.loads(self.captions.read_text())
        document["captions"].reverse()
        self.captions.write_text(json.dumps(document, ensure_ascii=False))
        originals = {path: digest(path) for path in (self.after, self.captions)}
        report = write_subtitles(self.after, self.captions, self.root / "generated")
        cues = read_srt(report["files"]["subtitles"])
        self.assertEqual([(cue["start_ms"], cue["end_ms"]) for cue in cues],
                         [(0, 1250), (1650, 3650), (3750, 4750)])
        self.assertEqual([cue["text"] for cue in cues], self.caption_values)
        self.assertEqual((report["cue_count"], report["audio_duration_ms"]), (3, 4750))
        self.assertFalse(report["review_required"])
        self.assertEqual(report["subtitles_sha256"], digest(Path(report["files"]["subtitles"])))
        self.assertEqual({path: digest(path) for path in originals}, originals)
        self.assertEqual(set(p.name for p in (self.root / "generated").iterdir()), {"subtitles.srt", "report.json"})

    def test_full_sentence_retiming_handles_speed_and_inserted_pause_boundaries(self):
        input_srt = self.baseline_subtitles()
        original_hash = digest(input_srt)
        report = retime_subtitles(input_srt, self.before, self.after, self.root / "retimed")
        cues = read_srt(report["files"]["subtitles"])
        self.assertEqual([(cue["start_ms"], cue["end_ms"]) for cue in cues],
                         [(0, 1250), (1650, 3650), (3750, 4750)])
        self.assertEqual([cue["text"] for cue in cues], self.caption_values)
        self.assertFalse(report["review_required"])
        self.assertEqual(report["timing_method"], "piecewise_proportional")
        self.assertEqual(digest(input_srt), original_hash)

    def test_interior_speed_mapping_is_flagged_and_deleted_pause_boundary_fails(self):
        self.pair = timeline_pair([8000, 8000], original_pauses=[1600, 0],
                                  edited_lengths=[4000, 8000], edited_pauses=[0, 0])
        self.save_pair()
        self.input_srt.write_text("1\n00:00:00,500 --> 00:00:00,900\n문장 일부\n\n", encoding="utf-8")
        report = retime_subtitles(self.input_srt, self.before, self.after, self.root / "partial")
        cue = read_srt(report["files"]["subtitles"])[0]
        self.assertEqual((cue["start_ms"], cue["end_ms"]), (250, 450))
        self.assertIn("within_sentence_timing_is_proportional_not_phoneme_aligned", report["warnings"])
        self.assertTrue(report["review_required"])
        self.input_srt.write_text("1\n00:00:01,100 --> 00:00:01,300\n쉼을 걸친 자막\n\n", encoding="utf-8")
        with self.assertRaises(EditorError) as error:
            retime_subtitles(self.input_srt, self.before, self.after, self.root / "ambiguous-pause")
        self.assertEqual(error.exception.code, "ambiguous_subtitle_timing")
        self.assert_absent(self.root / "ambiguous-pause")

    def test_replacement_text_requires_review_and_partial_replacement_is_rejected(self):
        self.pair = timeline_pair([8000, 8000], edited_lengths=[10000, 8000], replacement_ids=(0,))
        self.save_pair()
        self.save_captions(["기존 문장입니다.", "다음 문장입니다."])
        input_srt = self.baseline_subtitles()
        report = retime_subtitles(input_srt, self.before, self.after, self.root / "replacement-full")
        self.assertIn("replacement_text_requires_review", report["warnings"])
        self.assertTrue(report["review_required"])
        self.assertEqual(read_srt(report["files"]["subtitles"])[0]["text"], "기존 문장입니다.")
        generated = write_subtitles(self.after, self.captions, self.root / "replacement-captions")
        self.assertTrue(generated["review_required"])
        self.input_srt.write_text("1\n00:00:00,100 --> 00:00:00,900\n교체 문장의 일부\n\n", encoding="utf-8")
        with self.assertRaises(EditorError) as error:
            retime_subtitles(self.input_srt, self.before, self.after, self.root / "replacement-partial")
        self.assertEqual(error.exception.code, "ambiguous_subtitle_timing")
        self.assert_absent(self.root / "replacement-partial")

    def test_caption_schema_ids_and_injection_are_rejected(self):
        original = self.save_captions(self.caption_values)
        mutations = [
            lambda p: p.update(schema_version=True),
            lambda p: p.update(extra="unsupported"),
            lambda p: p["captions"].pop(),
            lambda p: p["captions"][1].update(sentence_id="S0001"),
            lambda p: p["captions"][0].update(sentence_id="unknown"),
            lambda p: p["captions"][0].update(text="문장\n\n2\n00:00:01,000 --> 00:00:02,000\n추가"),
            lambda p: p["captions"][0].update(text="잘못된\x00문자"),
            lambda p: p["captions"][0].update(text=False),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                document = copy.deepcopy(original)
                mutate(document)
                self.captions.write_text(json.dumps(document, ensure_ascii=False))
                destination = self.root / f"bad-captions-{index}"
                with self.assertRaises(EditorError):
                    write_subtitles(self.after, self.captions, destination)
                self.assert_absent(destination)
        self.captions.write_text('{"schema_version":1,"schema_version":1,"captions":[]}')
        with self.assertRaises(EditorError):
            write_subtitles(self.after, self.captions, self.root / "duplicate-json-key")

    def test_srt_parser_preserves_utf8_bom_crlf_and_rejects_malformed_cues(self):
        self.input_srt.write_bytes(b"\xef\xbb\xbf" + "7\r\n00:00:01,000 --> 00:00:02,000\r\n  한글 첫 줄\r\n다음 줄  \r\n\r\n".encode())
        self.assertEqual(read_srt(self.input_srt), [{"index": 7, "start_ms": 1000, "end_ms": 2000,
                                                   "text": "  한글 첫 줄\n다음 줄  "}])
        invalid = [
            "1\n00:00:01.000 --> 00:00:02.000\ntext\n",
            "1\n00:00:02,000 --> 00:00:01,000\ntext\n",
            "1\n00:00:00,000 --> 00:00:02,000\na\n\n2\n00:00:01,000 --> 00:00:03,000\nb\n",
            "1\n00:00:00,000 --> 00:00:01,000\na\n\n1\n00:00:01,000 --> 00:00:02,000\nb\n",
            "1\n00:00:00,000 --> 00:00:01,000\n\n",
            "1\n00:00:00,000 --> 00:00:01,000\na\u2028b\n",
        ]
        for index, text in enumerate(invalid):
            with self.subTest(case=index):
                self.input_srt.write_text(text, encoding="utf-8")
                with self.assertRaises(EditorError):
                    read_srt(self.input_srt)

    def test_timeline_structure_source_identity_and_association_are_checked(self):
        malformed = [
            lambda p: p.update(total_frames=True),
            lambda p: p.update(total_frames=p["total_frames"] + 1),
            lambda p: p["segments"][0].update(output_start_frame=1),
            lambda p: p["segments"][2].update(sentence_id="S0001"),
            lambda p: p["segments"][0].update(effects={"speed": float("nan")}),
        ]
        original = copy.deepcopy(self.pair[1])
        for index, mutate in enumerate(malformed):
            with self.subTest(case=index):
                document = copy.deepcopy(original)
                mutate(document)
                self.after.write_text(json.dumps(document))
                with self.assertRaises(EditorError) as error:
                    read_timeline(self.after)
                self.assertEqual(error.exception.code, "invalid_timeline")
        self.save_pair()
        input_srt = self.baseline_subtitles()
        for label, mutate in (
            ("project", lambda p: p.update(project_sha256="e" * 64)),
            ("source", lambda p: p["source_files"]["original.wav"].update(sha256="e" * 64)),
        ):
            with self.subTest(mismatch=label):
                document = copy.deepcopy(original)
                mutate(document)
                self.after.write_text(json.dumps(document))
                with self.assertRaises(EditorError) as error:
                    retime_subtitles(input_srt, self.before, self.after, self.root / label)
                self.assertEqual(error.exception.code, "timeline_mismatch")
                self.assert_absent(self.root / label)

    def test_25_minute_timeline_has_no_accumulated_rounding_drift(self):
        rate, count = 44100, 1500
        lengths = [rate - 1] * count
        lengths[-1] += count
        self.assertEqual(sum(lengths), rate * 25 * 60)
        edited_lengths = list(lengths)
        edited_lengths[0] *= 2
        self.pair = timeline_pair(lengths, edited_lengths=edited_lengths, rate=rate)
        self.save_pair()
        self.save_captions([f"{index + 1}번째 문장" for index in range(count)])
        baseline = self.baseline_subtitles()
        before_cues = read_srt(baseline)
        self.assertEqual(before_cues[-1]["end_ms"], 1_500_000)
        # Rounding and summing each duration would drift by 34 ms here.
        naive = sum((length * 1000 + rate // 2) // rate for length in lengths)
        self.assertNotEqual(naive, 1_500_000)
        report = retime_subtitles(baseline, self.before, self.after, self.root / "long-retimed")
        after_cues = read_srt(report["files"]["subtitles"])
        self.assertEqual(len(after_cues), count)
        for index in (0, count // 2, count - 1):
            segment = self.pair[1]["segments"][index]
            self.assertEqual(after_cues[index]["start_ms"], (segment["output_start_frame"] * 1000 + rate // 2) // rate)
            self.assertEqual(after_cues[index]["end_ms"], (segment["output_end_frame"] * 1000 + rate // 2) // rate)
        self.assertEqual(report["audio_duration_ms"], after_cues[-1]["end_ms"])

    def test_out_of_range_resolution_existing_outputs_and_input_change_fail_safely(self):
        self.input_srt.write_text("1\n00:00:04,000 --> 00:00:06,000\n범위 초과\n\n")
        with self.assertRaises(EditorError) as error:
            retime_subtitles(self.input_srt, self.before, self.after, self.root / "beyond")
        self.assertEqual(error.exception.code, "subtitle_out_of_range")
        destination = self.root / "existing"
        destination.mkdir()
        sentinel = destination / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(EditorError) as error:
            write_subtitles(self.after, self.captions, destination)
        self.assertEqual(error.exception.code, "output_exists")
        self.assertEqual(sentinel.read_text(), "keep")
        original_reader = subtitles.read_srt

        def change_input_then_read(path):
            self.captions.write_text(self.captions.read_text() + " ")
            return original_reader(path)

        with patch("ai_voice_editor.subtitles.read_srt", side_effect=change_input_then_read):
            with self.assertRaises(EditorError) as error:
                write_subtitles(self.after, self.captions, self.root / "changed-input")
        self.assertEqual(error.exception.code, "source_changed")
        self.assert_absent(self.root / "changed-input")
        self.pair = timeline_pair([1], rate=48000)
        self.save_pair()
        self.save_captions(["너무 짧음"])
        with self.assertRaises(EditorError):
            write_subtitles(self.after, self.captions, self.root / "submillisecond")
        self.assert_absent(self.root / "submillisecond")
        with self.assertRaises(EditorError) as error:
            read_timeline(self.root)
        self.assertEqual(error.exception.code, "invalid_path")


if __name__ == "__main__":
    unittest.main()
