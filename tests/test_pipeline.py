"""Delivery orchestration, cache association, and failure publication checks."""

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from ai_voice_editor.editing import EditorError
from ai_voice_editor.pipeline import build_project
from ai_voice_editor.subtitles import read_srt
from ai_voice_editor.workflow import run_job


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audio = self.root / "original.wav"
        with wave.open(str(self.audio), "wb") as output:
            output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            output.writeframes(struct.pack("<8000h", *[i % 1000 - 500 for i in range(8000)]))
        self.source_hash = hashlib.sha256(self.audio.read_bytes()).hexdigest()
        self.project = self.root / "project.json"
        self.plan = {"schema_version": 1,
                     "audio_format": {"sample_rate": 8000, "channels": 1, "sample_width": 2},
                     "sentences": [
                         {"id": "S001", "source": {"path": "original.wav", "start_frame": 0, "end_frame": 4000},
                          "edit": {"pause_after_frames": 800}},
                         {"id": "S002", "source": {"path": "original.wav", "start_frame": 4000, "end_frame": 8000}},
                     ]}
        self.save()
        self.captions = self.root / "captions.json"
        self.caption_plan = {"schema_version": 1, "captions": [
            {"sentence_id": "S001", "text": "첫 번째 문장입니다."},
            {"sentence_id": "S002", "text": "두 번째 문장입니다."},
        ]}
        self.captions.write_text(json.dumps(self.caption_plan, ensure_ascii=False))
        self.work = self.root / "work"

    def save(self, **kwargs):
        self.project.write_text(json.dumps(self.plan, **kwargs))

    def test_build_reuses_audio_and_delivers_exact_captions_without_approval(self):
        first = build_project(self.project, self.work, self.root / "first", captions_path=self.captions)
        self.save(indent=2)
        second = build_project(self.project, self.work, self.root / "second", captions_path=self.captions)
        self.assertFalse(first["audio_cache_hit"])
        self.assertTrue(second["audio_cache_hit"])
        self.assertEqual(first["audio_job_id"], second["audio_job_id"])
        self.assertEqual(second["review_state"], "pending")
        self.assertTrue(second["review_required"])
        self.assertEqual(second["total_frames"], 8800)
        self.assertNotEqual(second["render_project_sha256"], second["inputs"]["project"]["sha256"])
        self.assertEqual(Path(first["files"]["audio"]).read_bytes(), Path(second["files"]["audio"]).read_bytes())
        cues = read_srt(second["files"]["subtitles"])
        self.assertEqual([(c["start_ms"], c["end_ms"]) for c in cues], [(0, 500), (600, 1100)])
        self.assertEqual(cues[1]["text"], "두 번째 문장입니다.")
        self.assertEqual(set(p.name for p in (self.root / "second").iterdir()),
                         {"audio.wav", "timeline.json", "subtitles.srt", "report.json"})
        self.assertEqual(hashlib.sha256(self.audio.read_bytes()).hexdigest(), self.source_hash)

    def test_every_build_attempt_rejects_a_transiently_changed_source(self):
        original = self.audio.read_bytes()
        changed = bytearray(original)
        changed[-2:] = struct.pack("<h", 1234)
        video = self.root / "unused-video.mp4"
        video.write_bytes(b"Build must reject the changed source before media processing")
        for index, target in enumerate((("edited", False), ("baseline", False),
                                        ("edited", True), ("baseline", True))):
            with self.subTest(mode=target[0], force=target[1]):
                self.save()
                cache = self.root / f"cache-{index}"
                if target[1]:
                    run_job(self.project, cache)
                    self.save(indent=2)
                calls = []

                def temporarily_changed(*args, **kwargs):
                    operation = (kwargs.get("mode", "edited"), kwargs.get("force", False))
                    calls.append(operation)
                    if operation != target:
                        return run_job(*args, **kwargs)
                    self.audio.write_bytes(changed)
                    try:
                        return run_job(*args, **kwargs)
                    finally:
                        self.audio.write_bytes(original)

                destination = self.root / f"rejected-{index}"
                with patch("ai_voice_editor.pipeline.run_job", side_effect=temporarily_changed):
                    with self.assertRaises(EditorError) as error:
                        build_project(self.project, cache, destination,
                                      video_path=video if target != ("edited", False) else None)
                self.assertEqual(error.exception.code, "source_changed")
                self.assertEqual(calls[-1], target)
                self.assertFalse(destination.exists())
                self.assertEqual(list(self.root.glob(f".{destination.name}.tmp-*")), [])
                self.assertEqual(self.audio.read_bytes(), original)

    def test_build_rejects_a_transiently_changed_project_with_unchanged_sources(self):
        original = self.project.read_bytes()
        changed = json.loads(original)
        changed["sentences"][0]["edit"]["gain_db"] = -6

        def temporarily_changed(*args, **kwargs):
            self.project.write_text(json.dumps(changed))
            try:
                return run_job(*args, **kwargs)
            finally:
                self.project.write_bytes(original)

        destination = self.root / "changed-project"
        with patch("ai_voice_editor.pipeline.run_job", side_effect=temporarily_changed):
            with self.assertRaises(EditorError) as error:
                build_project(self.project, self.work, destination)
        self.assertEqual(error.exception.code, "source_changed")
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".changed-project.tmp-*")), [])
        self.assertEqual(self.project.read_bytes(), original)
        self.assertEqual(hashlib.sha256(self.audio.read_bytes()).hexdigest(), self.source_hash)

    def test_bad_caption_does_not_publish_delivery_or_approve_cached_audio(self):
        self.caption_plan["captions"].pop()
        self.captions.write_text(json.dumps(self.caption_plan))
        destination = self.root / "bad"
        with self.assertRaises(EditorError):
            build_project(self.project, self.work, destination, captions_path=self.captions)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".bad.tmp-*")), [])
        job = run_job(self.project, self.work)
        self.assertTrue(job["cache_hit"])
        self.assertNotEqual(job["review_state"], "approved")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg integration tools required")
    def test_video_build_refreshes_mixed_raw_hash_cache_association(self):
        self.plan["sentences"][0]["edit"] = {"gain_db": -3}
        self.save()
        old = run_job(self.project, self.work)
        self.save(indent=2)
        video = self.root / "source.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                        "-i", "color=c=blue:s=64x64:r=10:d=1", "-an", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-y", str(video)], check=True, timeout=15,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        result = build_project(self.project, self.work, self.root / "video-build",
                               captions_path=self.captions, video_path=video)
        self.assertEqual(result["video_mode"], "picture_copy")
        self.assertNotEqual(result["audio_attempt_id"], old["attempt_id"])
        self.assertTrue(Path(result["files"]["video"]).is_file())
        baseline = json.loads(Path(result["files"]["baseline_timeline"]).read_text())
        edited = json.loads(Path(result["files"]["timeline"]).read_text())
        self.assertEqual(baseline["project_sha256"], edited["project_sha256"])
        self.assertEqual(edited["project_sha256"], hashlib.sha256(self.project.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
