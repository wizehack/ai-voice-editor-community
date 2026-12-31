"""Assemble cached narration, measured captions and optional video delivery."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

from .editing import (
    EditorError, _OutputDirectory, _sha256, _write_json, _load_project,
    _assert_sources_unchanged, _sources_report, _integer, _number, _path,
)
from .subtitles import read_timeline, write_subtitles
from .workflow import run_job


def _timing(timeline):
    return [(s["sentence_id"], s["kind"], s["output_start_frame"], s["output_end_frame"])
            for s in timeline["segments"]]


def build_project(project_path, work_dir, output_dir, captions_path=None,
                  video_path=None, fps=30, timeout=120.0) -> dict:
    """Build a fresh delivery; completed audio attempts may be reused safely.

    Captions are supplied text, not automatic speech recognition. A source video
    must already correspond to the project's baseline narration timeline.
    """
    _integer(fps, "fps", 1, 60)
    _number(timeout, "timeout", 0.1, 600.0)
    project_snapshot = _load_project(project_path)
    source_snapshot = _sources_report(project_snapshot)
    paths = {"project": project_snapshot.path}
    try:
        if captions_path is not None:
            paths["captions"] = _path(captions_path, "captions path").resolve(strict=True)
        if video_path is not None:
            paths["video"] = _path(video_path, "video path").resolve(strict=True)
        hashes = {name: _sha256(path) for name, path in paths.items()}
        if hashes["project"] != project_snapshot.sha256:
            raise EditorError("Project changed while preparing the build", "source_changed")

        def checked_job(mode, force=False):
            job = run_job(paths["project"], work_dir, mode=mode, force=force)
            timeline = read_timeline(job["files"]["timeline"])
            if (job["request_project_sha256"] != project_snapshot.sha256
                    or timeline["source_files"] != source_snapshot
                    or timeline["audio_format"] != project_snapshot.audio_format):
                raise EditorError("Render inputs differ from the build's initial snapshot", "source_changed")
            if (timeline["mode"] != mode
                    or timeline["project_sha256"] != job["render_project_sha256"]
                    or timeline["audio_sha256"] != job["audio_sha256"]
                    or timeline["total_frames"] != job["total_frames"]):
                raise EditorError("Render timeline differs from the completed job", "output_validation_failed")
            return job, timeline

        with _OutputDirectory(output_dir) as transaction:
            edited, edited_timeline = checked_job("edited")
            baseline = None
            baseline_timeline = None
            if video_path is not None:
                baseline, baseline_timeline = checked_job("baseline")
                # Canonical JSON caching can span harmless whitespace edits.
                # Downstream timeline association intentionally uses raw hashes.
                # Fresh attempts keep that association explicit when needed.
                if baseline_timeline["project_sha256"] != edited_timeline["project_sha256"]:
                    edited, edited_timeline = checked_job("edited", force=True)
                    baseline, baseline_timeline = checked_job("baseline", force=True)
                if baseline_timeline["project_sha256"] != edited_timeline["project_sha256"]:
                    raise EditorError("Project changed between baseline and edited jobs", "source_changed")
            output = transaction.staging
            for name, filename in (("audio", "audio.wav"), ("timeline", "timeline.json")):
                shutil.copyfile(edited["files"][name], output / filename)
            if read_timeline(output / "timeline.json") != edited_timeline:
                raise EditorError("Cached timeline changed during copy", "source_changed")
            files = {name: str(transaction.destination / filename) for name, filename in (
                ("audio", "audio.wav"), ("timeline", "timeline.json"), ("report", "report.json"))}
            if baseline is not None:
                shutil.copyfile(baseline["files"]["timeline"], output / "baseline_timeline.json")
                if read_timeline(output / "baseline_timeline.json") != baseline_timeline:
                    raise EditorError("Baseline timeline changed during copy", "source_changed")
                files["baseline_timeline"] = str(transaction.destination / "baseline_timeline.json")
            warnings = []
            subtitle_report = None
            video_report = None
            with tempfile.TemporaryDirectory(prefix=".build-", dir=str(output)) as temporary:
                parts = Path(temporary)
                subtitles_file = None
                if captions_path is not None:
                    subtitle_report = write_subtitles(output / "timeline.json", paths["captions"],
                                                       parts / "subtitles")
                    subtitles_file = output / "subtitles.srt"
                    shutil.copyfile(subtitle_report["files"]["subtitles"], subtitles_file)
                    files["subtitles"] = str(transaction.destination / "subtitles.srt")
                    warnings.extend(subtitle_report.get("warnings", []))
                if video_path is not None:
                    if _timing(baseline_timeline) == _timing(edited_timeline):
                        from .media import mux_video
                        video_report = mux_video(paths["video"], output / "audio.wav", parts / "video",
                                                 subtitles_path=subtitles_file, timeout=timeout)
                        video_mode = "picture_copy"
                    else:
                        from .conformance import conform_video
                        video_report = conform_video(
                            paths["video"], output / "audio.wav", output / "baseline_timeline.json",
                            output / "timeline.json", parts / "video",
                            subtitles_path=subtitles_file, fps=fps, timeout=timeout)
                        video_mode = "timeline_conform"
                    shutil.copyfile(video_report["files"]["video"], output / "video.mp4")
                    files["video"] = str(transaction.destination / "video.mp4")
                    if "conformance" in video_report["files"]:
                        shutil.copyfile(video_report["files"]["conformance"], output / "conformance.json")
                        files["conformance"] = str(transaction.destination / "conformance.json")
                    warnings.extend(video_report.get("warnings", []))
                else:
                    video_mode = "none"
            for name, path in paths.items():
                if _sha256(path) != hashes[name]:
                    raise EditorError(f"Build input changed: {name}", "source_changed")
            _assert_sources_unchanged(project_snapshot)
            # Cache integrity is checked on read; verify the delivered copy too.
            audio_hash = _sha256(output / "audio.wav")
            if audio_hash != edited["audio_sha256"]:
                raise EditorError("Copied narration changed during delivery", "output_validation_failed")
            artifact_hashes = {name: _sha256(output / Path(path).name)
                               for name, path in files.items() if name != "report"}
            report = {
                "schema_version": 1, "status": "ok", "operation": "build_project",
                "technical_status": "technical_completed", "review_required": True,
                "review_state": "pending", "audio_job_id": edited["job_id"],
                "audio_attempt_id": edited["attempt_id"], "audio_cache_hit": edited["cache_hit"],
                "audio_sha256": audio_hash, "total_frames": edited["total_frames"],
                "render_project_sha256": edited_timeline["project_sha256"],
                "source_files": source_snapshot,
                "video_mode": video_mode, "subtitle_count": subtitle_report["cue_count"] if subtitle_report else 0,
                "inputs": {name: {"path": str(path), "sha256": hashes[name]} for name, path in paths.items()},
                "artifact_sha256": artifact_hashes, "warnings": warnings, "files": files,
                "notes": ["Technical completion does not approve pronunciation or naturalness.",
                          "Source video must correspond to the baseline narration.",
                          "Supplied SRT captions are selectable tracks; existing burned-in text remains in picture."],
            }
            _write_json(output / "report.json", report)
            transaction.publish()
            return report
    except EditorError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise EditorError(f"Build failed: {exc}", "io_error") from exc
