"""Workflow behavior: reusable outputs are verified, reviews are explicit."""

import hashlib
import json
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

from ai_voice_editor.editing import EditorError, render_project
from ai_voice_editor.workflow import job_status, record_review, run_job


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.audio = self.root / "source.wav"
        with wave.open(str(self.audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes(struct.pack("<" + "h" * 16000,
                                           *(i % 1000 - 500 for i in range(16000))))
        self.project = self.root / "project.json"
        self.plan = {
            "schema_version": 1,
            "audio_format": {"sample_rate": 8000, "channels": 1, "sample_width": 2},
            "sentences": [
                {"id": "S001", "source": {"path": "source.wav", "start_frame": 0, "end_frame": 8000}},
                {"id": "S002", "source": {"path": "source.wav", "start_frame": 8000, "end_frame": 16000}},
            ],
        }
        self.save()
        self.work = self.root / "workflow"
        self.work.mkdir()

    def save(self, indent=None):
        self.project.write_text(json.dumps(self.plan, indent=indent), encoding="utf-8")

    def attempt_path(self, result):
        return self.work / "jobs" / result["job_id"] / "attempts" / result["attempt_id"]

    def test_cache_hit_skips_renderer_and_canonical_whitespace_is_reusable(self):
        source_hash = digest(self.audio)
        first = run_job(self.project, self.work)
        original_files = {name: digest(path) for name, path in first["files"].items()}
        self.assertFalse(first["cache_hit"])
        self.assertEqual(first["review_state"], "pending")
        self.save(indent=4)
        with patch("ai_voice_editor.workflow.render_project", side_effect=AssertionError("cache miss")):
            second = run_job(self.project, self.work)
        self.assertTrue(second["cache_hit"])
        self.assertEqual((second["job_id"], second["attempt_id"]), (first["job_id"], first["attempt_id"]))
        self.assertNotEqual(second["request_project_sha256"], second["render_project_sha256"])
        self.assertEqual(original_files, {name: digest(path) for name, path in second["files"].items()})
        self.assertEqual(digest(self.audio), source_hash)

    def test_source_settings_and_package_changes_invalidate_cache(self):
        first = run_job(self.project, self.work)
        changed = bytearray(self.audio.read_bytes())
        changed[-2:] = struct.pack("<h", 1234)
        self.audio.write_bytes(changed)
        source_edit = run_job(self.project, self.work)
        self.plan["sentences"][1]["edit"] = {"gain_db": -3}
        self.save()
        setting_edit = run_job(self.project, self.work)
        with patch("ai_voice_editor.workflow.__version__", "future-test-version"):
            version_edit = run_job(self.project, self.work)
        results = (first, source_edit, setting_edit, version_edit)
        self.assertEqual(len({item["job_id"] for item in results}), 4)
        self.assertTrue(all(not item["cache_hit"] for item in results))
        self.assertTrue(all(Path(path).exists() for item in results for path in item["files"].values()))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for speed integration")
    def test_ffmpeg_build_fingerprint_participates_in_speed_cache_key(self):
        self.plan["sentences"][1]["edit"] = {"speed": 0.9}
        self.save()
        with patch("ai_voice_editor.workflow._runtime_fingerprint", return_value={"ffmpeg": "build-A"}):
            first = run_job(self.project, self.work)
        with patch("ai_voice_editor.workflow._runtime_fingerprint", return_value={"ffmpeg": "build-B"}):
            second = run_job(self.project, self.work)
        self.assertNotEqual(first["job_id"], second["job_id"])
        self.assertFalse(second["cache_hit"])

    def test_baseline_and_identity_jobs_do_not_require_ffmpeg(self):
        self.plan["sentences"][1]["edit"] = {"speed": 1.25}
        self.save()
        with patch.dict(os.environ, {"PATH": ""}), patch("subprocess.run") as runner:
            baseline = run_job(self.project, self.work, mode="baseline")
            self.plan["sentences"][1]["edit"] = {"speed": 1, "gain_db": 0}
            self.save()
            identity = run_job(self.project, self.work)
            runner.assert_not_called()
        self.assertEqual(baseline["audio_sha256"], identity["audio_sha256"])

    def test_corrupt_output_is_not_reused_and_external_files_are_preserved(self):
        first = run_job(self.project, self.work)
        audio = Path(first["files"]["audio"])
        changed = bytearray(audio.read_bytes())
        changed[-2:] = struct.pack("<h", 2000)
        audio.write_bytes(changed)
        sentinel = audio.parent / "external-note.txt"
        sentinel.write_text("keep this")
        second = run_job(self.project, self.work)
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertNotEqual(first["attempt_id"], second["attempt_id"])
        self.assertFalse(second["cache_hit"])
        self.assertEqual(audio.read_bytes(), changed)
        self.assertEqual(sentinel.read_text(), "keep this")
        state = job_status(self.work, first["job_id"])["jobs"][0]
        self.assertEqual(state["technical_status"], "technical_completed")
        self.assertIn("corrupt", [a["technical_status"] for a in state["attempts"]])

    def test_incomplete_attempt_is_retained_and_resumed_as_new_attempt(self):
        first = run_job(self.project, self.work)
        attempt = self.attempt_path(first)
        (attempt / "completed.json").unlink()
        sentinel = attempt / "external-note.txt"
        sentinel.write_text("interrupted attempt evidence")
        hashes = {name: digest(path) for name, path in first["files"].items()}
        second = run_job(self.project, self.work)
        self.assertFalse(second["cache_hit"])
        self.assertNotEqual(second["attempt_id"], first["attempt_id"])
        self.assertEqual(hashes, {name: digest(path) for name, path in first["files"].items()})
        self.assertEqual(sentinel.read_text(), "interrupted attempt evidence")
        self.assertFalse((attempt / "completed.json").exists())

    def test_failed_attempt_records_error_and_later_run_can_resume(self):
        with patch("ai_voice_editor.workflow.render_project", side_effect=EditorError("fixture failure", "ffmpeg_failed")):
            with self.assertRaises(EditorError) as error:
                run_job(self.project, self.work)
        self.assertEqual(error.exception.code, "ffmpeg_failed")
        failures = list(self.work.glob("jobs/*/attempts/*/failed.json"))
        self.assertEqual(len(failures), 1)
        self.assertEqual(json.loads(failures[0].read_text())["error"]["code"], "ffmpeg_failed")
        self.assertFalse(list(self.work.glob("jobs/*/attempts/*/completed.json")))
        result = run_job(self.project, self.work)
        state = job_status(self.work, result["job_id"])["jobs"][0]
        self.assertEqual([x["technical_status"] for x in state["attempts"]], ["failed", "technical_completed"])
        self.assertTrue(failures[0].exists())

    def test_changed_inputs_after_render_do_not_publish_workflow_completion(self):
        def changing_render(*args, **kwargs):
            result = render_project(*args, **kwargs)
            changed = bytearray(self.audio.read_bytes())
            changed[-2:] = struct.pack("<h", 3333)
            self.audio.write_bytes(changed)
            return result
        with patch("ai_voice_editor.workflow.render_project", side_effect=changing_render):
            with self.assertRaises(EditorError) as error:
                run_job(self.project, self.work)
        self.assertEqual(error.exception.code, "source_changed")
        self.assertFalse(list(self.work.glob("jobs/*/attempts/*/completed.json")))
        failure = json.loads(next(self.work.glob("jobs/*/attempts/*/failed.json")).read_text())
        self.assertEqual(failure["error"]["code"], "source_changed")

    def test_review_events_append_and_never_infer_approval(self):
        result = run_job(self.project, self.work)
        self.assertEqual(result["technical_status"], "technical_completed")
        self.assertEqual(result["review_state"], "pending")
        first = record_review(self.work, result["job_id"], "inconclusive", "사용자", "차이를 모르겠다")
        first_bytes = Path(first["file"]).read_bytes()
        second = record_review(self.work, result["job_id"], "rejected", "사용자", "다시 수정")
        third = record_review(self.work, result["job_id"], "approved", "사용자", "이 음성 승인",
                              expected_audio_sha256=result["audio_sha256"])
        self.assertEqual(len({item["file"] for item in (first, second, third)}), 3)
        self.assertEqual(Path(first["file"]).read_bytes(), first_bytes)
        self.assertEqual(third["review"]["attempt_id"], result["attempt_id"])
        self.assertEqual(third["review"]["audio_sha256"], result["audio_sha256"])
        cached = run_job(self.project, self.work)
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["review_state"], "approved")
        self.assertEqual(job_status(self.work, result["job_id"])["jobs"][0]["review_state"], "approved")

    def test_approval_requires_exact_hash_and_current_inputs(self):
        result = run_job(self.project, self.work)
        for expected, code in ((None, "review_hash_required"), ("0" * 64, "review_version_mismatch")):
            with self.subTest(expected=expected):
                with self.assertRaises(EditorError) as error:
                    record_review(self.work, result["job_id"], "approved", "user", expected_audio_sha256=expected)
                self.assertEqual(error.exception.code, code)
        self.plan["sentences"][1]["edit"] = {"pause_after_frames": 10}
        self.save()
        with self.assertRaises(EditorError) as error:
            record_review(self.work, result["job_id"], "approved", "user",
                          expected_audio_sha256=result["audio_sha256"])
        self.assertEqual(error.exception.code, "source_changed")
        self.assertFalse(list(self.work.glob("jobs/*/reviews/*.json")))
        self.assertFalse(job_status(self.work, result["job_id"])["jobs"][0]["inputs_current"])

    def test_workspace_bound_status_and_review_reject_external_stored_project_before_read(self):
        result = run_job(self.project, self.work)
        source_hash = digest(self.audio)
        checks = (
            lambda: job_status(self.work, result["job_id"], allowed_root=self.work),
            lambda: job_status(self.work, allowed_root=self.work),
            lambda: record_review(self.work, result["job_id"], "approved", "fixture reviewer",
                                  expected_audio_sha256=result["audio_sha256"], allowed_root=self.work),
        )
        with patch("ai_voice_editor.workflow._load_project",
                   side_effect=AssertionError("External project must not be opened")) as loader:
            for index, check in enumerate(checks):
                with self.subTest(operation=index), self.assertRaises(EditorError) as error:
                    check()
                self.assertEqual(error.exception.code, "invalid_path")
            loader.assert_not_called()
        self.assertFalse(list(self.work.glob("jobs/*/reviews/*.json")))
        self.assertEqual(digest(self.audio), source_hash)
        # Existing CLI/Python callers remain unrestricted unless they opt in.
        self.assertTrue(job_status(self.work, result["job_id"])["jobs"][0]["inputs_current"])
        local = job_status(self.work, result["job_id"], allowed_root=self.root)
        self.assertTrue(local["jobs"][0]["inputs_current"])
        review = record_review(self.work, result["job_id"], "inconclusive", "fixture reviewer",
                               allowed_root=self.root)
        self.assertEqual(review["review_state"], "inconclusive")

    @unittest.skipUnless(hasattr(os, "symlink"), "Symlinks are unavailable")
    def test_workspace_guard_resolves_stored_project_symlinks(self):
        local_project = self.work / "project.json"
        local_project.write_bytes(self.project.read_bytes())
        (self.work / "source.wav").write_bytes(self.audio.read_bytes())
        cache = self.work / "cache"
        result = run_job(local_project, cache)
        self.assertTrue(job_status(cache, result["job_id"], allowed_root=self.work)["jobs"][0]["inputs_current"])
        local_project.unlink()
        local_project.symlink_to(self.project)
        with patch("ai_voice_editor.workflow._load_project",
                   side_effect=AssertionError("External symlink target must not be opened")) as loader:
            with self.assertRaises(EditorError) as error:
                job_status(cache, result["job_id"], allowed_root=self.work)
            self.assertEqual(error.exception.code, "invalid_path")
            loader.assert_not_called()

    def test_force_keeps_previous_outputs_and_does_not_carry_review_to_new_attempt(self):
        first = run_job(self.project, self.work)
        record_review(self.work, first["job_id"], "approved", "user",
                      expected_audio_sha256=first["audio_sha256"])
        hashes = {key: digest(path) for key, path in first["files"].items()}
        forced = run_job(self.project, self.work, force=True)
        self.assertEqual(forced["job_id"], first["job_id"])
        self.assertNotEqual(forced["attempt_id"], first["attempt_id"])
        self.assertFalse(forced["cache_hit"])
        self.assertEqual(forced["review_state"], "pending")
        self.assertEqual(hashes, {key: digest(path) for key, path in first["files"].items()})

    @unittest.skipUnless(os.name == "posix", "flock locking is tested on POSIX")
    def test_concurrent_lock_fails_fast_and_terminated_worker_leaves_no_stale_lock(self):
        import fcntl
        with (self.work / ".workflow.lock").open("w+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(EditorError) as error:
                run_job(self.project, self.work)
            self.assertEqual(error.exception.code, "job_locked")
        code = "import os,sys,fcntl; f=open(sys.argv[1],'r+b'); fcntl.flock(f,fcntl.LOCK_EX); os._exit(0)"
        terminated = subprocess.run([sys.executable, "-c", code, str(self.work / ".workflow.lock")], timeout=5)
        self.assertEqual(terminated.returncode, 0)
        self.assertEqual(run_job(self.project, self.work)["technical_status"], "technical_completed")

    @unittest.skipUnless(hasattr(os, "symlink"), "Symlinks are unavailable")
    def test_symlink_work_root_and_artifacts_do_not_escape_or_get_deleted(self):
        outside = self.root / "outside"
        outside.mkdir()
        linked = self.root / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(EditorError) as error:
            run_job(self.project, linked)
        self.assertEqual(error.exception.code, "invalid_path")
        self.assertEqual(list(outside.iterdir()), [])
        result = run_job(self.project, self.work)
        target = Path(result["files"]["audio"])
        target.unlink()
        target.symlink_to(self.audio)
        source_hash = digest(self.audio)
        recovered = run_job(self.project, self.work)
        self.assertNotEqual(result["attempt_id"], recovered["attempt_id"])
        self.assertTrue(target.is_symlink())
        self.assertEqual(digest(self.audio), source_hash)

    def test_status_and_invalid_metadata_are_structured_and_leave_foreign_files(self):
        self.assertEqual(job_status(self.work)["jobs"], [])
        with self.assertRaises(EditorError) as missing:
            job_status(self.work, "0" * 64)
        self.assertEqual(missing.exception.code, "job_not_found")
        with self.assertRaises(EditorError) as invalid:
            job_status(self.work, "../other")
        self.assertEqual(invalid.exception.code, "invalid_job_id")
        result = run_job(self.project, self.work)
        job = self.work / "jobs" / result["job_id"]
        sentinel = job / "external.txt"
        sentinel.write_text("keep")
        (job / "job.json").write_text('{"signature": {}, "job_id": "bad"}')
        with self.assertRaises(EditorError) as broken:
            run_job(self.project, self.work, force=True)
        self.assertEqual(broken.exception.code, "invalid_job")
        self.assertEqual(sentinel.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
