"""Verified render reuse and explicit, version-bound listening records.

Artifacts and review events are immutable through this API. Failed, interrupted
or corrupted attempts remain available for inspection; another attempt gets a
new directory. A cache hit is never a listening approval. Linux advisory locks
are released by the operating system even when a worker process terminates.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import uuid

from . import __version__
from .editing import (
    EditorError, _assert_sources_unchanged, _invalid_constant, _load_project,
    _path, _probe, _source_report, _unique_object, render_project,
)


_JOB_ID = re.compile(r"[0-9a-f]{64}\Z")
_EVENT_ID = re.compile(r"[0-9a-f]{32}\Z")
_MAX_JSON_BYTES = 32 * 1024 * 1024
_MAX_ENTRIES = 10000
_OUTPUT_NAMES = {"audio": "audio.wav", "timeline": "timeline.json", "report": "report.json"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _job_id(value) -> str:
    if not isinstance(value, str) or _JOB_ID.fullmatch(value) is None:
        raise EditorError("job_id must be a lowercase 64-character hexadecimal key", "invalid_job_id")
    return value


def _directory(path: Path, create: bool = False) -> Path:
    """Reject symlinked directory components before any workflow access."""
    absolute = path.absolute()
    for component in (*reversed(absolute.parents), absolute):
        try:
            info = component.lstat()
        except FileNotFoundError:
            if not create:
                raise
            try:
                component.mkdir()
            except FileExistsError:
                pass
            info = component.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise EditorError(f"Workflow directory must not be a file or symlink: {component}",
                              "invalid_path")
    return absolute


def _root(work_dir, create: bool = False) -> Path:
    try:
        return _directory(_path(work_dir, "workflow directory"), create=create)
    except EditorError:
        raise
    except OSError as exc:
        raise EditorError(f"Cannot access workflow directory: {exc}", "io_error") from exc


def _resolve_allowed_root(allowed_root) -> Path | None:
    if allowed_root is None:
        return None
    try:
        root = _path(allowed_root, "allowed workspace root").resolve(strict=True)
        if not root.is_dir():
            raise EditorError("Allowed workspace root must be a directory", "invalid_path")
        return root
    except EditorError:
        raise
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot resolve allowed workspace root: {exc}", "invalid_path") from exc


def _require_allowed_path(path, allowed_root: Path | None, label: str) -> None:
    """Check stored paths before their contents can be opened by an input probe."""
    if allowed_root is None:
        return
    try:
        _path(path, label).resolve().relative_to(allowed_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise EditorError(f"{label} must stay inside the allowed workspace", "invalid_path") from exc


def _regular(path: Path) -> None:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise EditorError(f"Expected a regular workflow file: {path}", "invalid_path")
    except OSError as exc:
        raise EditorError(f"Cannot access workflow file: {exc}", "io_error") from exc


def _open_read(path: Path):
    _regular(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise EditorError(f"Expected a regular workflow file: {path}", "invalid_path")
    return os.fdopen(descriptor, "rb")


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with _open_read(path) as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    try:
        with _open_read(path) as stream:
            data = stream.read(_MAX_JSON_BYTES + 1)
        if len(data) > _MAX_JSON_BYTES:
            raise EditorError("Workflow metadata exceeds the size limit", "invalid_job")
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_invalid_constant)
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except EditorError:
        raise
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        raise EditorError(f"Cannot read workflow metadata {path.name}: {exc}", "invalid_job") from exc


def _write_new_json(path: Path, value: dict) -> None:
    """Publish a complete immutable JSON file, never replacing an existing file."""
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                      allow_nan=False).encode("utf-8") + b"\n"
    if len(data) > _MAX_JSON_BYTES:
        raise EditorError("Workflow metadata exceeds the size limit", "invalid_job")
    _directory(path.parent)
    temporary = path.parent / ("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                         getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def _lock(root: Path):
    try:
        import fcntl
    except ImportError as exc:
        raise EditorError("Workflow locking currently requires a platform with flock",
                          "workflow_lock_unavailable") from exc
    lock_path = root / ".workflow.lock"
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise EditorError(f"Cannot open workflow lock: {exc}", "invalid_path") from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise EditorError("Workflow lock must be a regular file", "invalid_path")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EditorError("Another operation holds this workflow lock", "job_locked") from exc
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _runtime_fingerprint(required: bool) -> dict:
    if not required:
        return {"ffmpeg": None}
    executable = shutil.which("ffmpeg")
    if not executable:
        raise EditorError("FFmpeg is required for this render job", "ffmpeg_not_found")
    try:
        result = subprocess.run([executable, "-hide_banner", "-version"],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=10, check=False)
    except subprocess.TimeoutExpired as exc:
        raise EditorError("FFmpeg version check timed out", "ffmpeg_timeout") from exc
    except OSError as exc:
        raise EditorError(f"Cannot inspect FFmpeg: {exc}", "ffmpeg_failed") from exc
    if result.returncode != 0 or not result.stdout.lower().startswith("ffmpeg version "):
        raise EditorError("FFmpeg did not return a valid version", "ffmpeg_failed")
    return {"ffmpeg": {"version": result.stdout.splitlines()[0],
                        "build_sha256": hashlib.sha256(result.stdout.encode()).hexdigest()}}


def _snapshot(project_path, mode: str) -> tuple[dict, str]:
    project = _load_project(project_path)
    # The load above validates the JSON and every PCM source. Reading the JSON
    # again is followed by a raw hash check so a changing manifest cannot get a
    # cache key for a different set of inputs.
    document = _read_json(project.path)
    if _hash_file(project.path) != project.sha256:
        raise EditorError("Project changed while preparing the render job", "source_changed")
    _assert_sources_unchanged(project)
    needs_ffmpeg = mode == "edited" and any(s.speed != 1.0 for s in project.sentences)
    signature = {
        "schema_version": 1,
        "package_version": __version__,
        "mode": mode,
        "project_path": str(project.path),
        "canonical_project": document,
        "canonical_project_sha256": _digest(document),
        "sources": {name: _source_report(source) for name, source in sorted(project.sources.items())},
        "runtime": _runtime_fingerprint(needs_ffmpeg),
    }
    return signature, project.sha256


def _load_job(root: Path, key: str, allowed_root: Path | None = None) -> tuple[Path, dict]:
    _job_id(key)
    try:
        job_dir = _directory(root / "jobs" / key)
    except FileNotFoundError as exc:
        raise EditorError(f"Render job does not exist: {key}", "job_not_found") from exc
    record = _read_json(job_dir / "job.json")
    signature = record.get("signature")
    if (type(record.get("schema_version")) is not int or record["schema_version"] != 1 or
            record.get("job_id") != key or
            not isinstance(signature, dict) or _digest(signature) != key):
        raise EditorError("Job metadata does not match its content key", "invalid_job")
    if (signature.get("schema_version") != 1 or
            signature.get("mode") not in ("baseline", "edited") or
            not isinstance(signature.get("package_version"), str) or
            not isinstance(signature.get("project_path"), str) or
            not Path(signature["project_path"]).is_absolute() or
            not isinstance(signature.get("canonical_project"), dict) or
            _digest(signature["canonical_project"]) != signature.get("canonical_project_sha256") or
            not isinstance(signature.get("sources"), dict) or
            not isinstance(signature.get("runtime"), dict)):
        raise EditorError("Job signature fields are invalid", "invalid_job")
    _require_allowed_path(signature["project_path"], allowed_root, "Stored project path")
    _directory(job_dir / "attempts")
    return job_dir, record


def _create_or_load_job(root: Path, key: str, signature: dict) -> tuple[Path, dict]:
    jobs = _directory(root / "jobs", create=True)
    job_dir = jobs / key
    try:
        job_dir.mkdir()
    except FileExistsError:
        return _load_job(root, key)
    _directory(job_dir / "attempts", create=True)
    record = {"schema_version": 1, "job_id": key, "created_at": _now(), "signature": signature}
    _write_new_json(job_dir / "job.json", record)
    return job_dir, record


def _inputs_current(signature: dict) -> bool:
    try:
        project = _load_project(signature["project_path"])
        document = _read_json(project.path)
        if _digest(document) != signature["canonical_project_sha256"]:
            return False
        if _hash_file(project.path) != project.sha256:
            return False
        actual = {name: _source_report(source) for name, source in sorted(project.sources.items())}
        _assert_sources_unchanged(project)
        return actual == signature["sources"]
    except (EditorError, KeyError, TypeError, OSError):
        return False


def _attempts(job_dir: Path) -> list[Path]:
    entries = list((job_dir / "attempts").iterdir())
    if len(entries) > _MAX_ENTRIES:
        raise EditorError("Too many workflow attempts", "invalid_job")
    return sorted((p for p in entries if _EVENT_ID.fullmatch(p.name)), key=lambda p: p.name)


def _verify_attempt(job_dir: Path, job: dict, attempt_dir: Path,
                    completion: dict | None = None) -> dict:
    _directory(attempt_dir)
    attempt = _read_json(attempt_dir / "attempt.json")
    complete = completion if completion is not None else _read_json(attempt_dir / "completed.json")
    key, attempt_id = job["job_id"], attempt_dir.name
    for record in (attempt, complete):
        if record.get("job_id") != key or record.get("attempt_id") != attempt_id:
            raise EditorError("Attempt identity does not match its directory", "invalid_job")
    if (complete.get("technical_status") != "technical_completed" or
            not isinstance(complete.get("completed_at"), str) or
            not isinstance(attempt.get("created_at"), str) or
            not isinstance(attempt.get("project_sha256"), str) or
            complete.get("project_sha256") != attempt["project_sha256"]):
        raise EditorError("Attempt has no technical completion record", "invalid_job")
    output = _directory(attempt_dir / "output")
    expected_files = {kind: str(output / filename) for kind, filename in _OUTPUT_NAMES.items()}
    if complete.get("files") != expected_files:
        raise EditorError("Completed attempt paths are inconsistent", "invalid_job")
    hashes = complete.get("artifact_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(_OUTPUT_NAMES):
        raise EditorError("Completed attempt lacks artifact hashes", "invalid_job")
    for kind, file_path in expected_files.items():
        if _hash_file(Path(file_path)) != hashes[kind]:
            raise EditorError(f"Cached {kind} changed after completion", "cache_corrupt")
    audio = _probe(Path(expected_files["audio"]))
    timeline = _read_json(Path(expected_files["timeline"]))
    report = _read_json(Path(expected_files["report"]))
    signature = job["signature"]
    source_reports = signature["sources"]
    if (complete.get("canonical_project_sha256") != signature["canonical_project_sha256"] or
            complete.get("source_files") != source_reports):
        raise EditorError("Completed attempt input binding is inconsistent", "cache_corrupt")
    for result in (timeline, report):
        if (result.get("status") != "ok" or result.get("mode") != signature["mode"] or
                result.get("total_frames") != audio.frames or
                result.get("audio_format") != audio.audio_format or
                result.get("audio_sha256") != audio.sha256 or
                result.get("source_files") != source_reports or
                result.get("project_sha256") != attempt.get("project_sha256")):
            raise EditorError("Cached render metadata is inconsistent", "cache_corrupt")
    if report.get("files") != expected_files or complete.get("audio_sha256") != audio.sha256:
        raise EditorError("Cached output references are inconsistent", "cache_corrupt")
    if complete.get("total_frames") != audio.frames:
        raise EditorError("Cached output length is inconsistent", "cache_corrupt")
    return complete


def _scan(job_dir: Path, job: dict) -> tuple[list[dict], list[dict]]:
    verified, summaries = [], []
    for path in _attempts(job_dir):
        summary = {"attempt_id": path.name, "technical_status": "incomplete", "created_at": ""}
        try:
            _directory(path)
            initial = _read_json(path / "attempt.json")
            if (initial.get("job_id") != job["job_id"] or initial.get("attempt_id") != path.name or
                    not isinstance(initial.get("created_at"), str)):
                raise EditorError("Attempt identity or timestamp is invalid", "invalid_job")
            summary["created_at"] = initial["created_at"]
            if (path / "completed.json").exists() or (path / "completed.json").is_symlink():
                complete = _verify_attempt(job_dir, job, path)
                verified.append(complete)
                summary.update({"technical_status": "technical_completed",
                                "audio_sha256": complete["audio_sha256"]})
            elif (path / "failed.json").exists() or (path / "failed.json").is_symlink():
                failed = _read_json(path / "failed.json")
                if failed.get("job_id") != job["job_id"] or failed.get("attempt_id") != path.name:
                    raise EditorError("Failed attempt identity is inconsistent", "invalid_job")
                summary.update({"technical_status": "failed", "error": failed.get("error")})
        except (EditorError, OSError, ValueError, TypeError, KeyError) as exc:
            summary.update({"technical_status": "corrupt", "error": str(exc)})
        summaries.append(summary)
    verified.sort(key=lambda item: (item["completed_at"], item["attempt_id"]))
    summaries.sort(key=lambda item: (item["created_at"], item["attempt_id"]))
    return verified, summaries


def _reviews(job_dir: Path, completion: dict) -> list[dict]:
    directory = job_dir / "reviews"
    if not directory.exists() and not directory.is_symlink():
        return []
    _directory(directory)
    entries = list(directory.iterdir())
    if len(entries) > _MAX_ENTRIES:
        raise EditorError("Too many review events", "invalid_job")
    result = []
    for path in entries:
        if path.suffix != ".json" or _EVENT_ID.fullmatch(path.stem) is None:
            continue
        item = _read_json(path)
        if (item.get("review_id") != path.stem or item.get("job_id") != completion["job_id"] or
                item.get("decision") not in ("approved", "rejected", "inconclusive") or
                not isinstance(item.get("created_at"), str) or
                not isinstance(item.get("attempt_id"), str) or
                _EVENT_ID.fullmatch(item["attempt_id"]) is None or
                not isinstance(item.get("reviewer"), str)):
            raise EditorError("Invalid review ledger event", "invalid_review")
        if item.get("attempt_id") == completion["attempt_id"]:
            if any(item.get(name) != completion[name] for name in (
                "audio_sha256", "artifact_sha256", "project_sha256",
                "canonical_project_sha256", "source_files"
            )):
                raise EditorError("Review event refers to a different audio version", "invalid_review")
            result.append(item)
    return sorted(result, key=lambda item: (item["created_at"], item["review_id"]))


def _result(job_dir: Path, job: dict, complete: dict, cache_hit: bool,
            request_project_sha256: str) -> dict:
    reviews = _reviews(job_dir, complete)
    return {
        "schema_version": 1, "status": "ok", "operation": "run_job",
        "job_id": job["job_id"], "attempt_id": complete["attempt_id"],
        "technical_status": "technical_completed", "cache_hit": cache_hit,
        "review_state": reviews[-1]["decision"] if reviews else "pending",
        "latest_review": reviews[-1] if reviews else None,
        "package_version": job["signature"]["package_version"],
        "canonical_project_sha256": job["signature"]["canonical_project_sha256"],
        "request_project_sha256": request_project_sha256,
        "render_project_sha256": complete["project_sha256"],
        "audio_sha256": complete["audio_sha256"], "total_frames": complete["total_frames"],
        "files": complete["files"],
    }


def run_job(project_path, work_dir, mode: str = "edited", force: bool = False) -> dict:
    """Render once or reuse a hash-verified completed attempt of the same job."""
    if mode not in ("baseline", "edited") or type(force) is not bool:
        raise EditorError("mode must be baseline/edited and force must be boolean", "invalid_argument")
    root = _root(work_dir, create=True)
    try:
        with _lock(root):
            signature, raw_hash = _snapshot(project_path, mode)
            key = _digest(signature)
            job_dir, job = _create_or_load_job(root, key, signature)
            verified, _ = _scan(job_dir, job)
            if verified and not force:
                if not _inputs_current(signature):
                    raise EditorError("Job inputs changed during cache verification", "source_changed")
                return _result(job_dir, job, verified[-1], True, raw_hash)
            attempt_id = uuid.uuid4().hex
            attempt_dir = job_dir / "attempts" / attempt_id
            attempt_dir.mkdir()
            initial = {"schema_version": 1, "job_id": key, "attempt_id": attempt_id,
                       "created_at": _now(), "project_sha256": raw_hash, "forced": force}
            _write_new_json(attempt_dir / "attempt.json", initial)
            try:
                rendered = render_project(project_path, attempt_dir / "output", mode=mode)
                if rendered.get("project_sha256") != raw_hash or not _inputs_current(signature):
                    raise EditorError("Job inputs changed during rendering", "source_changed")
                output_files = {kind: str(attempt_dir / "output" / name)
                                for kind, name in _OUTPUT_NAMES.items()}
                if rendered.get("files") != output_files:
                    raise EditorError("Renderer returned unexpected file paths", "invalid_job")
                completion = {
                    "schema_version": 1, "job_id": key, "attempt_id": attempt_id,
                    "technical_status": "technical_completed", "completed_at": _now(),
                    "project_sha256": raw_hash, "audio_sha256": rendered["audio_sha256"],
                    "canonical_project_sha256": signature["canonical_project_sha256"],
                    "source_files": signature["sources"],
                    "total_frames": rendered["total_frames"], "files": output_files,
                    "artifact_sha256": {kind: _hash_file(Path(path)) for kind, path in output_files.items()},
                }
                _verify_attempt(job_dir, job, attempt_dir, completion)
                _write_new_json(attempt_dir / "completed.json", completion)
            except Exception as exc:
                error = exc if isinstance(exc, EditorError) else EditorError(
                    f"Render job failed: {exc}", "io_error" if isinstance(exc, OSError) else "internal_error")
                failure = {"schema_version": 1, "job_id": key, "attempt_id": attempt_id,
                           "technical_status": "failed", "failed_at": _now(),
                           "error": {"code": error.code, "message": str(error)}}
                try:
                    _write_new_json(attempt_dir / "failed.json", failure)
                except (OSError, EditorError):
                    pass
                if error is exc:
                    raise
                raise error from exc
            return _result(job_dir, job, completion, False, raw_hash)
    except EditorError:
        raise
    except OSError as exc:
        raise EditorError(f"Workflow operation failed: {exc}", "io_error") from exc


def record_review(work_dir, job_id: str, decision: str, reviewer: str, note: str = "",
                  expected_audio_sha256: str | None = None, *, allowed_root=None) -> dict:
    """Append an explicit review, optionally confining stored inputs to a workspace."""
    key = _job_id(job_id)
    if decision not in ("approved", "rejected", "inconclusive"):
        raise EditorError("decision must be approved, rejected or inconclusive", "invalid_argument")
    if (not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 128 or
            "\0" in reviewer or not isinstance(note, str) or len(note) > 4000 or "\0" in note):
        raise EditorError("reviewer/note must be bounded text", "invalid_argument")
    if decision == "approved" and expected_audio_sha256 is None:
        raise EditorError("Approval requires the exact reviewed audio SHA-256", "review_hash_required")
    if expected_audio_sha256 is not None and (
        not isinstance(expected_audio_sha256, str) or _JOB_ID.fullmatch(expected_audio_sha256) is None
    ):
        raise EditorError("expected_audio_sha256 must be a lowercase SHA-256", "invalid_argument")
    boundary = _resolve_allowed_root(allowed_root)
    _require_allowed_path(work_dir, boundary, "Workflow directory")
    root = _root(work_dir)
    try:
        with _lock(root):
            job_dir, job = _load_job(root, key, allowed_root=boundary)
            verified, _ = _scan(job_dir, job)
            if not verified:
                raise EditorError("No verified completed attempt can be reviewed", "job_not_complete")
            complete = verified[-1]
            if expected_audio_sha256 is not None and expected_audio_sha256 != complete["audio_sha256"]:
                raise EditorError("The reviewed audio differs from the latest completed attempt",
                                  "review_version_mismatch")
            if not _inputs_current(job["signature"]):
                raise EditorError("Inputs changed since this render; render the current project first",
                                  "source_changed")
            _reviews(job_dir, complete)
            directory = _directory(job_dir / "reviews", create=True)
            review_id = uuid.uuid4().hex
            event = {
                "schema_version": 1, "review_id": review_id, "created_at": _now(),
                "job_id": key, "attempt_id": complete["attempt_id"],
                "audio_sha256": complete["audio_sha256"],
                "artifact_sha256": complete["artifact_sha256"],
                "canonical_project_sha256": job["signature"]["canonical_project_sha256"],
                "project_sha256": complete["project_sha256"],
                "source_files": job["signature"]["sources"],
                "decision": decision, "reviewer": reviewer.strip(), "note": note,
            }
            _write_new_json(directory / (review_id + ".json"), event)
            return {"schema_version": 1, "status": "ok", "operation": "record_review",
                    "technical_status": "technical_completed", "review_state": decision,
                    "review": event, "file": str(directory / (review_id + ".json"))}
    except EditorError:
        raise
    except OSError as exc:
        raise EditorError(f"Cannot record review: {exc}", "io_error") from exc


def job_status(work_dir, job_id: str | None = None, *, allowed_root=None) -> dict:
    """Inspect records, optionally confining their stored inputs to a workspace."""
    if job_id is not None:
        _job_id(job_id)
    boundary = _resolve_allowed_root(allowed_root)
    _require_allowed_path(work_dir, boundary, "Workflow directory")
    root = _root(work_dir)
    try:
        jobs_path = root / "jobs"
        if not jobs_path.exists() and not jobs_path.is_symlink():
            if job_id is not None:
                raise EditorError(f"Render job does not exist: {job_id}", "job_not_found")
            return {"schema_version": 1, "status": "ok", "operation": "job_status", "jobs": []}
        _directory(jobs_path)
        names = [job_id] if job_id is not None else sorted(
            path.name for path in jobs_path.iterdir() if _JOB_ID.fullmatch(path.name))
        if len(names) > _MAX_ENTRIES:
            raise EditorError("Too many render jobs", "invalid_job")
        summaries = []
        for key in names:
            job_dir, job = _load_job(root, key, allowed_root=boundary)
            verified, attempts = _scan(job_dir, job)
            complete = verified[-1] if verified else None
            reviews = _reviews(job_dir, complete) if complete else []
            summaries.append({
                "job_id": key,
                "technical_status": "technical_completed" if complete else (
                    attempts[-1]["technical_status"] if attempts else "incomplete"),
                "inputs_current": _inputs_current(job["signature"]),
                "package_version": job["signature"]["package_version"],
                "mode": job["signature"]["mode"],
                "latest_completed_attempt_id": complete["attempt_id"] if complete else None,
                "latest_attempt_id": attempts[-1]["attempt_id"] if attempts else None,
                "latest_attempt_status": attempts[-1]["technical_status"] if attempts else None,
                "audio_sha256": complete["audio_sha256"] if complete else None,
                "files": complete["files"] if complete else None,
                "review_state": reviews[-1]["decision"] if reviews else "pending",
                "latest_review": reviews[-1] if reviews else None,
                "attempts": attempts,
            })
        return {"schema_version": 1, "status": "ok", "operation": "job_status", "jobs": summaries}
    except EditorError:
        raise
    except OSError as exc:
        raise EditorError(f"Cannot inspect workflow status: {exc}", "io_error") from exc
