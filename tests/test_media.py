"""Media integration checks using generated picture and measurement signals."""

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

from ai_voice_editor.editing import EditorError
from ai_voice_editor.media import import_audio, mux_video


AVAILABLE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def write_wave(path, duration=2, rate=48000, channels=2, frequency=None):
    count = round(duration * rate)
    values = [round(4000 * math.sin(2 * math.pi * frequency * i / rate))
              if frequency else 0 for i in range(count)]
    interleaved = [value for value in values for _ in range(channels)]
    data = struct.pack("<" + "h" * len(interleaved), *interleaved)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(data)
    return data


def read_wave(path):
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        return params, source.readframes(params.nframes)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(*arguments):
    result = subprocess.run(list(map(str, arguments)), capture_output=True,
                            text=True, timeout=20, check=False)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout


@unittest.skipUnless(AVAILABLE, "FFmpeg and FFprobe are required for media integration")
class MediaIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_temp = tempfile.TemporaryDirectory()
        cls.fixtures = Path(cls.fixture_temp.name)
        cls.silent = cls.fixtures / "silent.wav"
        cls.voice = cls.fixtures / "new voice.wav"
        cls.other = cls.fixtures / "other.wav"
        cls.video = cls.fixtures / "original.mp4"
        cls.no_audio = cls.fixtures / "picture-only.mp4"
        cls.multiple = cls.fixtures / "multiple.mkv"
        write_wave(cls.silent)
        cls.voice_pcm = write_wave(cls.voice, frequency=880)
        write_wave(cls.other, frequency=330)
        command("ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                "color=c=navy:s=64x64:r=25:d=2", "-i", cls.silent,
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
                "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", cls.video)
        command("ffmpeg", "-nostdin", "-v", "error", "-i", cls.video,
                "-map", "0:v:0", "-c", "copy", cls.no_audio)
        command("ffmpeg", "-nostdin", "-v", "error", "-i", cls.video,
                "-i", cls.other, "-i", cls.voice, "-map", "0:v:0", "-map", "1:a:0",
                "-map", "2:a:0", "-c:v", "copy", "-c:a", "pcm_s16le", cls.multiple)

    @classmethod
    def tearDownClass(cls):
        cls.fixture_temp.cleanup()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def assert_no_output(self, destination):
        self.assertFalse(destination.exists())
        self.assertEqual(list(destination.parent.glob(f".{destination.name}.tmp-*")), [])

    def test_wav_import_preserves_pcm_and_source_then_refuses_overwrite(self):
        before = digest(self.voice)
        output = self.root / "imported"
        report = import_audio(self.voice, output)
        params, data = read_wave(report["files"]["audio"])
        self.assertEqual(data, self.voice_pcm)
        self.assertEqual((params.framerate, params.nchannels, params.sampwidth), (48000, 2, 2))
        self.assertEqual(report["duration_frames"], params.nframes)
        self.assertEqual(report["input"]["sha256"], before)
        self.assertEqual(digest(self.voice), before)
        self.assertEqual(set(p.name for p in output.iterdir()), {"audio.wav", "report.json"})
        previous = (output / "report.json").read_bytes()
        with self.assertRaises(EditorError) as error:
            import_audio(self.voice, output)
        self.assertEqual(error.exception.code, "output_exists")
        self.assertEqual((output / "report.json").read_bytes(), previous)

    def test_mp3_import_resamples_and_downmixes_a_real_decode(self):
        mp3 = self.root / "source.mp3"
        command("ffmpeg", "-nostdin", "-v", "error", "-i", self.voice,
                "-c:a", "libmp3lame", "-b:a", "128k", mp3)
        before = digest(mp3)
        report = import_audio(mp3, self.root / "decoded", sample_rate=16000, channels=1)
        params, data = read_wave(report["files"]["audio"])
        self.assertEqual((params.framerate, params.nchannels, params.sampwidth), (16000, 1, 2))
        self.assertAlmostEqual(params.nframes / 16000, 2, delta=0.03)
        self.assertGreater(max(map(abs, struct.unpack("<" + "h" * (len(data) // 2), data))), 1000)
        self.assertEqual(digest(mp3), before)
        self.assertEqual(report["input"]["audio_codec"], "mp3")

    def test_multiple_audio_stream_selection_uses_requested_ordinal(self):
        before = digest(self.multiple)
        selected = import_audio(self.multiple, self.root / "selected", audio_stream=1)
        self.assertEqual(selected["input"]["audio_stream"], 1)
        self.assertEqual(selected["input"]["audio_stream_index"], 2)
        self.assertEqual(read_wave(selected["files"]["audio"])[1], self.voice_pcm)
        self.assertEqual(digest(self.multiple), before)
        for stream in (-1, 2, True):
            with self.subTest(stream=stream):
                destination = self.root / ("bad-stream-" + str(stream))
                with self.assertRaises(EditorError):
                    import_audio(self.multiple, destination, audio_stream=stream)
                self.assert_no_output(destination)

    def test_video_without_audio_is_not_reported_as_success(self):
        destination = self.root / "no-audio"
        with self.assertRaises(EditorError) as error:
            import_audio(self.no_audio, destination)
        self.assertEqual(error.exception.code, "no_audio_stream")
        self.assert_no_output(destination)

    def test_mux_replaces_audio_preserves_picture_packets_and_embeds_new_subtitles(self):
        subtitles = self.root / "captions.srt"
        subtitles.write_text("1\n00:00:00,000 --> 00:00:00,900\n첫 문장\n\n"
                             "2\n00:00:01,000 --> 00:00:02,000\n둘째 문장\n", encoding="utf-8")
        inputs = {p: digest(p) for p in (self.video, self.voice, subtitles)}
        report = mux_video(self.video, self.voice, self.root / "mux", subtitles_path=subtitles)
        output = Path(report["files"]["video"])
        self.assertTrue(report["output"]["decode_verified"])
        self.assertEqual(report["output"]["subtitle_count"], 1)
        self.assertEqual(report["output"]["audio_codec"], "aac")
        self.assertAlmostEqual(report["output"]["video_seconds"], 2, places=3)
        self.assertAlmostEqual(report["output"]["audio_seconds"], 2, places=2)
        self.assertEqual({p: digest(p) for p in inputs}, inputs)
        def picture_packets(path):
            data = command("ffprobe", "-v", "error", "-select_streams", "v:0",
                           "-show_packets", "-show_entries", "packet=data_hash",
                           "-show_data_hash", "sha256", "-of", "json", path)
            return [packet["data_hash"] for packet in json.loads(data)["packets"]]
        self.assertEqual(picture_packets(self.video), picture_packets(output))
        rendered_subtitles = command("ffmpeg", "-nostdin", "-v", "error", "-i", output,
                                     "-map", "0:s:0", "-f", "srt", "-")
        self.assertIn("첫 문장", rendered_subtitles)
        self.assertIn("둘째 문장", rendered_subtitles)
        # The source movie's track is silence. Nonzero decoded samples verify
        # that the supplied narration replaced it instead of being omitted.
        decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(output),
                                  "-map", "0:a:0", "-ac", "1", "-ar", "48000",
                                  "-f", "s16le", "-"], capture_output=True, timeout=20, check=True).stdout
        values = array("h", decoded)
        if sys.byteorder != "little":
            values.byteswap()
        rms = math.sqrt(sum(v * v for v in values) / len(values))
        self.assertGreater(rms, 2000)
        self.assertEqual(set(p.name for p in output.parent.iterdir()), {"video.mp4", "report.json"})

    def test_mux_omits_previous_subtitle_and_audio_tracks(self):
        old_srt = self.root / "old.srt"
        old_srt.write_text("1\n00:00:00,000 --> 00:00:01,900\nOLD CAPTION\n")
        old_movie = self.root / "with-old-captions.mp4"
        command("ffmpeg", "-nostdin", "-v", "error", "-i", self.video, "-i", old_srt,
                "-map", "0:v:0", "-map", "0:a:0", "-map", "1:s:0",
                "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text", old_movie)
        report = mux_video(old_movie, self.voice, self.root / "new-movie")
        data = json.loads(command("ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                  report["files"]["video"]))
        self.assertEqual([s["codec_type"] for s in data["streams"]], ["video", "audio"])
        self.assertEqual(report["output"]["subtitle_count"], 0)

    def test_duration_mismatch_requires_conforming_without_publishing(self):
        short = self.root / "short.wav"
        write_wave(short, duration=1.2, frequency=880)
        destination = self.root / "mismatch"
        with self.assertRaises(EditorError) as error:
            mux_video(self.video, short, destination)
        self.assertEqual(error.exception.code, "duration_mismatch")
        self.assertIn("Conform", str(error.exception))
        self.assert_no_output(destination)

    def test_noncopyable_picture_codec_is_explicitly_rejected(self):
        unsupported = self.root / "mpeg4-picture.mp4"
        command("ffmpeg", "-nostdin", "-v", "error", "-i", self.no_audio,
                "-c:v", "mpeg4", unsupported)
        destination = self.root / "unsupported-codec"
        with self.assertRaises(EditorError) as error:
            mux_video(unsupported, self.voice, destination)
        self.assertEqual(error.exception.code, "unsupported_video_codec")
        self.assert_no_output(destination)

    def test_subtitle_validation_does_not_silently_drop_invalid_or_late_cues(self):
        cases = (b"not SRT", b"\xff", b"1\n00:00:01,500 --> 00:00:02,100\nToo late\n")
        for index, content in enumerate(cases):
            with self.subTest(index=index):
                source = self.root / f"bad-{index}.srt"
                source.write_bytes(content)
                destination = self.root / f"bad-captions-{index}"
                with self.assertRaises(EditorError) as error:
                    mux_video(self.video, self.voice, destination, subtitles_path=source)
                self.assertIn(error.exception.code, {"invalid_subtitles", "subtitle_out_of_range"})
                self.assert_no_output(destination)

    def test_ffmpeg_failure_timeout_and_input_change_clean_partial_outputs(self):
        original_run = subprocess.run
        for mode in ("failure", "timeout", "source-change"):
            with self.subTest(mode=mode):
                source = self.root / (mode + ".wav")
                shutil.copyfile(self.voice, source)
                destination = self.root / (mode + "-result")
                calls = []
                def simulate(args, **kwargs):
                    calls.append((args, kwargs))
                    if Path(args[0]).name != "ffmpeg":
                        return original_run(args, **kwargs)
                    if mode == "timeout":
                        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
                    if mode == "failure":
                        return subprocess.CompletedProcess(args, 1, "", "simulated decode failure")
                    result = original_run(args, **kwargs)
                    with source.open("ab") as changed:
                        changed.write(b"concurrent modification")
                    return result
                with patch("ai_voice_editor.media.subprocess.run", side_effect=simulate):
                    with self.assertRaises(EditorError) as error:
                        import_audio(source, destination, timeout=2)
                self.assertEqual(error.exception.code, {"failure": "ffmpeg_failed", "timeout": "ffmpeg_timeout",
                                                        "source-change": "source_changed"}[mode])
                self.assert_no_output(destination)
                self.assertTrue(all(call[1]["timeout"] == 2 for call in calls))
                self.assertTrue(all(not call[1].get("shell", False) for call in calls))


class MediaValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audio = self.root / "input.wav"
        write_wave(self.audio, duration=0.1)

    def test_invalid_options_urls_and_nonregular_files_are_rejected_before_tools(self):
        for options in ({"sample_rate": True}, {"sample_rate": 7999}, {"channels": 3},
                        {"timeout": float("nan")}, {"timeout": 0}, {"audio_stream": "0"}):
            with self.subTest(options=options), patch("ai_voice_editor.media.subprocess.run") as runner:
                with self.assertRaises(EditorError):
                    import_audio(self.audio, self.root / "invalid", **options)
                runner.assert_not_called()
        paths = ["https://example.invalid/media.mp3", "file:///etc/passwd", str(self.root)]
        if hasattr(os, "mkfifo"):
            fifo = self.root / "fifo.wav"
            os.mkfifo(fifo)
            paths.append(str(fifo))
        for path in paths:
            with self.subTest(path=path), patch("ai_voice_editor.media.subprocess.run") as runner:
                with self.assertRaises(EditorError) as error:
                    import_audio(path, self.root / "invalid-path")
                self.assertEqual(error.exception.code, "invalid_path")
                runner.assert_not_called()

    def test_missing_probe_tool_returns_specific_error(self):
        with patch("ai_voice_editor.media.shutil.which", return_value=None):
            with self.assertRaises(EditorError) as error:
                import_audio(self.audio, self.root / "missing")
        self.assertEqual(error.exception.code, "ffprobe_not_found")
        self.assertFalse((self.root / "missing").exists())


if __name__ == "__main__":
    unittest.main()
