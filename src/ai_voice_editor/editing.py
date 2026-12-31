"""Sentence assembly and explicit effects for project-relative PCM16 WAV.

All coordinates are integer sample frames. The editor copies the selected
PCM bytes unless an effect is requested, and inserts explicit silence. It
does not trim, normalize or generate speech. Successful output directories
are published only after source consistency and output length checks.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import wave


MAX_PROJECT_BYTES = 2 * 1024 * 1024
MAX_SENTENCES = 10_000
CHUNK_FRAMES = 65_536
MAX_WAV_DATA_BYTES = 0xFFFFFFFF - 36
FFMPEG_TIMEOUT_SECONDS = 60
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


class EditorError(Exception):
    """An expected validation, input or output failure."""

    def __init__(self, message: str, code: str = "invalid_project") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class _Source:
    path: Path
    relative_path: str
    frames: int
    audio_format: dict
    sha256: str


@dataclass(frozen=True)
class _Clip:
    source: _Source
    start: int
    end: int

    @property
    def frames(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class _Sentence:
    id: str
    original: _Clip
    replacement: _Clip | None
    original_pause: int
    edited_pause: int
    speed: float = 1.0
    gain_db: float = 0.0


@dataclass(frozen=True)
class _Project:
    path: Path
    audio_format: dict
    sentences: tuple[_Sentence, ...]
    sources: dict[str, _Source]
    sha256: str


def _path(value, label: str) -> Path:
    try:
        path = Path(value).expanduser()
        if "\0" in str(path):
            raise ValueError("path contains a null character")
        return path
    except (TypeError, ValueError, OSError) as exc:
        raise EditorError(f"Invalid {label}: {exc}", "invalid_path") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise EditorError(f"Expected a regular file: {path}", "invalid_path")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise EditorError(f"Cannot read {path}: {exc}", "io_error") from exc
    return digest.hexdigest()


def _integer(value, label: str, minimum: int = 0, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        limit = f" through {maximum}" if maximum is not None else " or greater"
        raise EditorError(f"{label} must be an integer {minimum}{limit}")
    return value


def _number(value, label: str, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float):
        raise EditorError(f"{label} must be a finite number from {minimum} through {maximum}")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise EditorError(f"{label} must be a finite number from {minimum} through {maximum}") from exc
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise EditorError(f"{label} must be a finite number from {minimum} through {maximum}")
    return number


def _object(value, label: str, allowed: set[str], required: set[str]) -> dict:
    if not isinstance(value, dict):
        raise EditorError(f"{label} must be an object")
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise EditorError(f"Unsupported keys in {label}: {', '.join(sorted(unknown))}")
    if missing:
        raise EditorError(f"Missing keys in {label}: {', '.join(sorted(missing))}")
    return value


def _check_format(value: dict, label: str = "audio_format") -> dict:
    value = _object(value, label, {"sample_rate", "channels", "sample_width"},
                    {"sample_rate", "channels", "sample_width"})
    rate = _integer(value["sample_rate"], f"{label}.sample_rate", 8000, 192000)
    channels = _integer(value["channels"], f"{label}.channels", 1, 2)
    width = _integer(value["sample_width"], f"{label}.sample_width", 2, 2)
    return {"sample_rate": rate, "channels": channels, "sample_width": width}


def _probe(path: Path, relative_path: str = "") -> _Source:
    """Validate the complete declared PCM data as well as the WAV header."""
    try:
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise EditorError(f"Expected a regular WAV file: {path}", "invalid_path")
        with wave.open(str(path), "rb") as audio:
            if audio.getcomptype() != "NONE":
                raise EditorError(f"Only uncompressed PCM WAV is supported: {path}", "unsupported_audio")
            audio_format = _check_format({
                "sample_rate": audio.getframerate(),
                "channels": audio.getnchannels(),
                "sample_width": audio.getsampwidth(),
            }, f"WAV format ({path})")
            frames = audio.getnframes()
            frame_size = audio_format["channels"] * audio_format["sample_width"]
            remaining = frames
            while remaining:
                requested = min(CHUNK_FRAMES, remaining)
                data = audio.readframes(requested)
                if len(data) != requested * frame_size:
                    raise EditorError(f"WAV PCM data is truncated: {path}", "invalid_audio")
                remaining -= requested
        digest = _sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ino
        ):
            raise EditorError(f"Source changed while inspecting: {path}", "source_changed")
    except EditorError:
        raise
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        raise EditorError(f"Cannot inspect WAV {path}: {exc}", "invalid_audio") from exc
    return _Source(path, relative_path, frames, audio_format, digest)


def _source_report(source: _Source) -> dict:
    return {
        "duration_frames": source.frames,
        "audio_format": source.audio_format,
        "sha256": source.sha256,
    }


def inspect_audio(path) -> dict:
    """Inspect a complete PCM16 WAV without changing it."""
    try:
        resolved = _path(path, "audio path").resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot resolve audio path: {exc}", "io_error") from exc
    source = _probe(resolved)
    return {
        "schema_version": 1,
        "status": "ok",
        "path": str(resolved),
        **_source_report(source),
        "duration_seconds": source.frames / source.audio_format["sample_rate"],
    }


def _unique_object(pairs) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise EditorError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str):
    raise EditorError(f"Non-finite JSON value is not supported: {value}")


def _check_wav_size(frames: int, audio_format: dict) -> None:
    if frames * audio_format["channels"] * audio_format["sample_width"] > MAX_WAV_DATA_BYTES:
        raise EditorError("Output exceeds the supported RIFF WAV size limit", "output_too_large")


def _selected(sentence: _Sentence, mode: str) -> tuple[_Clip, int, str]:
    if mode == "baseline":
        return sentence.original, sentence.original_pause, "original"
    if sentence.replacement is not None:
        return sentence.replacement, sentence.edited_pause, "replacement"
    return sentence.original, sentence.edited_pause, "original"


def _total(sentences: tuple[_Sentence, ...], mode: str) -> int:
    """Return nominal frames; tempo output length must be measured on render."""
    result = 0
    for sentence in sentences:
        clip, pause, _ = _selected(sentence, mode)
        speed = sentence.speed if mode == "edited" else 1.0
        result += round(clip.frames / speed) + pause
    return result


def _load_project(project_path) -> _Project:
    try:
        path = _path(project_path, "project path").resolve(strict=True)
        if not stat.S_ISREG(path.stat().st_mode):
            raise EditorError(f"Expected a regular project file: {path}", "invalid_path")
        with path.open("rb") as project_file:
            raw = project_file.read(MAX_PROJECT_BYTES + 1)
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot read project: {exc}", "io_error") from exc
    if len(raw) > MAX_PROJECT_BYTES:
        raise EditorError("Project JSON exceeds the 2 MiB limit", "project_too_large")
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                              parse_constant=_invalid_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise EditorError(f"Invalid project JSON: {exc}") from exc
    document = _object(document, "project", {"schema_version", "audio_format", "sentences"},
                       {"schema_version", "audio_format", "sentences"})
    _integer(document["schema_version"], "schema_version", 1, 1)
    audio_format = _check_format(document["audio_format"])
    entries = document["sentences"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_SENTENCES:
        raise EditorError(f"sentences must contain 1 through {MAX_SENTENCES} items")

    root = path.parent
    sources: dict[str, _Source] = {}

    def clip(value, label: str) -> _Clip:
        value = _object(value, label, {"path", "start_frame", "end_frame"},
                        {"path", "start_frame", "end_frame"})
        raw_path = value["path"]
        if not isinstance(raw_path, str) or not raw_path or "\0" in raw_path:
            raise EditorError(f"{label}.path must be a nonempty relative path", "invalid_path")
        relative = Path(raw_path)
        if relative.is_absolute() or PureWindowsPath(raw_path).drive:
            raise EditorError(f"{label}.path must be project-relative", "invalid_path")
        try:
            resolved = (root / relative).resolve(strict=True)
            normalized = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise EditorError(f"Source path leaves the project directory: {raw_path}", "invalid_path") from exc
        except (OSError, RuntimeError) as exc:
            raise EditorError(f"Cannot resolve source {raw_path}: {exc}", "io_error") from exc
        if normalized not in sources:
            source = _probe(resolved, normalized)
            if source.audio_format != audio_format:
                raise EditorError(f"Source format does not match audio_format: {raw_path}", "format_mismatch")
            sources[normalized] = source
        source = sources[normalized]
        start = _integer(value["start_frame"], f"{label}.start_frame")
        end = _integer(value["end_frame"], f"{label}.end_frame", 1)
        if end <= start or end > source.frames:
            raise EditorError(f"Invalid frame range in {label}: [{start}, {end}) for {source.frames} frames")
        return _Clip(source, start, end)

    sentences = []
    seen_ids = set()
    for index, entry in enumerate(entries):
        label = f"sentences[{index}]"
        entry = _object(entry, label, {"id", "source", "pause_after_frames", "edit"}, {"id", "source"})
        sentence_id = entry["id"]
        if not isinstance(sentence_id, str) or _ID.fullmatch(sentence_id) is None:
            raise EditorError(f"Invalid sentence id in {label}")
        if sentence_id in seen_ids:
            raise EditorError(f"Duplicate sentence id: {sentence_id}")
        seen_ids.add(sentence_id)
        original = clip(entry["source"], f"{label}.source")
        original_pause = _integer(entry.get("pause_after_frames", 0), f"{label}.pause_after_frames")
        edit = _object(entry.get("edit", {}), f"{label}.edit",
                       {"replacement", "pause_after_frames", "speed", "gain_db"}, set())
        replacement = clip(edit["replacement"], f"{label}.edit.replacement") if "replacement" in edit else None
        edited_pause = _integer(edit.get("pause_after_frames", original_pause), f"{label}.edit.pause_after_frames")
        speed = _number(edit.get("speed", 1.0), f"{label}.edit.speed", 0.5, 2.0)
        gain_db = _number(edit.get("gain_db", 0.0), f"{label}.edit.gain_db", -24.0, 12.0)
        sentences.append(_Sentence(sentence_id, original, replacement, original_pause,
                                   edited_pause, speed, gain_db))
    project = _Project(path, audio_format, tuple(sentences), sources, hashlib.sha256(raw).hexdigest())
    for mode in ("baseline", "edited"):
        _check_wav_size(_total(project.sentences, mode), audio_format)
    return project


def _sources_report(project: _Project) -> dict:
    return {name: _source_report(source) for name, source in sorted(project.sources.items())}


def _assert_sources_unchanged(project: _Project) -> None:
    for name, source in project.sources.items():
        if _sha256(source.path) != source.sha256:
            raise EditorError(f"Source changed during processing: {name}", "source_changed")


def validate_project(project_path) -> dict:
    """Validate the project and all referenced WAV data, without producing files."""
    project = _load_project(project_path)
    _assert_sources_unchanged(project)
    requires_ffmpeg = any(sentence.speed != 1.0 for sentence in project.sentences)
    estimated_edited_frames = _total(project.sentences, "edited")
    return {
        "schema_version": 1,
        "status": "ok",
        "project_sha256": project.sha256,
        "audio_format": project.audio_format,
        "sentence_count": len(project.sentences),
        "baseline_frames": _total(project.sentences, "baseline"),
        "edited_frames": None if requires_ffmpeg else estimated_edited_frames,
        "edited_frames_exact": not requires_ffmpeg,
        "estimated_edited_frames": estimated_edited_frames,
        "requires_ffmpeg": requires_ffmpeg,
        "source_files": _sources_report(project),
    }


def _write_silence(output: wave.Wave_write, frames: int, frame_size: int) -> None:
    zeros = b"\0" * (min(CHUNK_FRAMES, frames) * frame_size)
    while frames:
        count = min(CHUNK_FRAMES, frames)
        output.writeframesraw(zeros[:count * frame_size])
        frames -= count


def _copy_frames(output: wave.Wave_write, source_path: Path, start: int, count: int,
                 audio_format: dict) -> None:
    frame_size = audio_format["channels"] * audio_format["sample_width"]
    with wave.open(str(source_path), "rb") as source:
        actual = {"sample_rate": source.getframerate(), "channels": source.getnchannels(),
                  "sample_width": source.getsampwidth()}
        if actual != audio_format or source.getcomptype() != "NONE":
            raise EditorError(f"Source format changed: {source_path}", "source_changed")
        source.setpos(start)
        while count:
            block_frames = min(CHUNK_FRAMES, count)
            data = source.readframes(block_frames)
            if len(data) != block_frames * frame_size:
                raise EditorError(f"Source PCM data is truncated: {source_path}", "invalid_audio")
            output.writeframesraw(data)
            count -= block_frames


def _open_output(path: Path, audio_format: dict, total_frames: int) -> wave.Wave_write:
    output = wave.open(str(path), "wb")
    output.setnchannels(audio_format["channels"])
    output.setsampwidth(audio_format["sample_width"])
    output.setframerate(audio_format["sample_rate"])
    output.setnframes(total_frames)
    return output


def _verify_output(path: Path, audio_format: dict, expected_frames: int) -> str:
    with wave.open(str(path), "rb") as output:
        actual_format = {"sample_rate": output.getframerate(), "channels": output.getnchannels(),
                         "sample_width": output.getsampwidth()}
        if output.getnframes() != expected_frames or actual_format != audio_format:
            raise EditorError("Output WAV length or format is inconsistent", "output_validation_failed")
    return _sha256(path)


def _scale_samples(data: bytes, typecode: str, scale: float) -> bytes:
    """Quantize to PCM16, rejecting overflow rather than clipping samples."""
    values = array(typecode)
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    result = array("h")
    for value in values:
        scaled = value * scale
        if not math.isfinite(scaled):
            raise EditorError("Audio effect produced a non-finite sample", "invalid_audio")
        if scaled < -32768.0 or scaled > 32767.0:
            raise EditorError("Requested effect would clip PCM16 audio; reduce gain_db", "clipping")
        result.append(round(scaled))
    if sys.byteorder != "little":
        result.byteswap()
    return result.tobytes()


def _gain_clip(clip: _Clip, output_path: Path, audio_format: dict, gain_db: float) -> int:
    """Apply gain to the selected range without changing its frame count."""
    frame_size = audio_format["channels"] * 2
    gain = 10.0 ** (gain_db / 20.0)
    with wave.open(str(clip.source.path), "rb") as source:
        actual = {"sample_rate": source.getframerate(), "channels": source.getnchannels(),
                  "sample_width": source.getsampwidth()}
        if actual != audio_format or source.getcomptype() != "NONE":
            raise EditorError(f"Source format changed: {clip.source.path}", "source_changed")
        source.setpos(clip.start)
        remaining = clip.frames
        with _open_output(output_path, audio_format, clip.frames) as output:
            while remaining:
                count = min(CHUNK_FRAMES, remaining)
                data = source.readframes(count)
                if len(data) != count * frame_size:
                    raise EditorError(f"Source PCM data is truncated: {clip.source.path}", "invalid_audio")
                output.writeframesraw(_scale_samples(data, "h", gain))
                remaining -= count
    _verify_output(output_path, audio_format, clip.frames)
    return clip.frames


def _tempo_clip(clip: _Clip, output_path: Path, audio_format: dict,
                speed: float, gain_db: float, work_dir: Path) -> int:
    """Run atempo on an isolated range, then measure and safely quantize it."""
    executable = shutil.which("ffmpeg")
    if not executable:
        raise EditorError("FFmpeg is required for a nonidentity speed edit", "ffmpeg_not_found")
    input_path = work_dir / "input.wav"
    raw_path = work_dir / "tempo.f32le"
    error_path = work_dir / "ffmpeg.log"
    with _open_output(input_path, audio_format, clip.frames) as output:
        _copy_frames(output, clip.source.path, clip.start, clip.frames, audio_format)

    # Bound temporary output without assuming atempo's exact sample count.
    # Hitting this generous cap is a failure, never a silently truncated success.
    frame_limit = math.ceil(clip.frames / speed) + 2 * audio_format["sample_rate"]
    raw_byte_limit = frame_limit * audio_format["channels"] * 4
    command = [
        executable, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-threads", "1", "-filter_threads", "1", "-protocol_whitelist", "file",
        "-i", str(input_path), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-af", f"atempo={speed:.17g}", "-ac", str(audio_format["channels"]),
        "-ar", str(audio_format["sample_rate"]), "-c:a", "pcm_f32le",
        "-f", "f32le", "-fs", str(raw_byte_limit), "-y", str(raw_path),
    ]
    try:
        with error_path.open("wb") as error_log:
            completed = subprocess.run(command, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=error_log,
                                       timeout=FFMPEG_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as exc:
        raise EditorError(f"FFmpeg exceeded {FFMPEG_TIMEOUT_SECONDS} seconds for one sentence",
                          "ffmpeg_timeout") from exc
    except OSError as exc:
        raise EditorError(f"Cannot execute FFmpeg: {exc}", "ffmpeg_failed") from exc
    if completed.returncode != 0:
        with error_path.open("rb") as error_log:
            detail = error_log.read(2048).decode("utf-8", errors="replace").strip()
        suffix = f": {detail}" if detail else ""
        raise EditorError(f"FFmpeg exited with status {completed.returncode}{suffix}", "ffmpeg_failed")
    try:
        raw_stat = raw_path.stat()
    except OSError as exc:
        raise EditorError("FFmpeg did not produce PCM data", "invalid_audio") from exc
    if not stat.S_ISREG(raw_stat.st_mode):
        raise EditorError("FFmpeg output must be a regular file", "invalid_audio")
    frame_size = audio_format["channels"] * 4
    if raw_stat.st_size == 0 or raw_stat.st_size % frame_size:
        raise EditorError("FFmpeg produced empty or incomplete PCM frames", "invalid_audio")
    if raw_stat.st_size >= raw_byte_limit:
        raise EditorError("FFmpeg output reached its temporary size cap", "output_too_large")
    actual_frames = raw_stat.st_size // frame_size
    _check_wav_size(actual_frames, audio_format)
    gain = (10.0 ** (gain_db / 20.0)) * 32768.0
    remaining = actual_frames
    with raw_path.open("rb") as source, _open_output(output_path, audio_format, actual_frames) as output:
        while remaining:
            count = min(CHUNK_FRAMES, remaining)
            data = source.read(count * frame_size)
            if len(data) != count * frame_size:
                raise EditorError("Effect PCM data became truncated", "invalid_audio")
            output.writeframesraw(_scale_samples(data, "f", gain))
            remaining -= count
    _verify_output(output_path, audio_format, actual_frames)
    return actual_frames


def _render_audio(project: _Project, sentences: tuple[_Sentence, ...], mode: str, path: Path) -> dict:
    _check_wav_size(_total(sentences, mode), project.audio_format)
    frame_size = project.audio_format["channels"] * project.audio_format["sample_width"]
    segments = []
    cursor = 0
    # A seekable WAV updates its final header on close; tempo length is measured
    # from the processed samples, not imposed by a trim or a padding operation.
    with _open_output(path, project.audio_format, 0) as output:
        for sentence in sentences:
            selected, pause, role = _selected(sentence, mode)
            processed = mode == "edited" and (sentence.speed != 1.0 or sentence.gain_db != 0.0)
            if processed:
                with tempfile.TemporaryDirectory(prefix=".effect-", dir=str(path.parent)) as temporary:
                    work_dir = Path(temporary)
                    processed_path = work_dir / "processed.wav"
                    if sentence.speed != 1.0:
                        actual_frames = _tempo_clip(selected, processed_path, project.audio_format,
                                                    sentence.speed, sentence.gain_db, work_dir)
                    else:
                        actual_frames = _gain_clip(selected, processed_path, project.audio_format,
                                                   sentence.gain_db)
                    _check_wav_size(cursor + actual_frames + pause, project.audio_format)
                    _copy_frames(output, processed_path, 0, actual_frames, project.audio_format)
            else:
                actual_frames = selected.frames
                _check_wav_size(cursor + actual_frames + pause, project.audio_format)
                _copy_frames(output, selected.source.path, selected.start, actual_frames, project.audio_format)
            segment = {
                "sentence_id": sentence.id,
                "kind": "speech",
                "source_role": role,
                "source_path": selected.source.relative_path,
                "source_start_frame": selected.start,
                "source_end_frame": selected.end,
                "output_start_frame": cursor,
                "output_end_frame": cursor + actual_frames,
                "original_source_path": sentence.original.source.relative_path,
                "original_start_frame": sentence.original.start,
                "original_end_frame": sentence.original.end,
            }
            if processed:
                segment["effects"] = {"speed": sentence.speed, "gain_db": sentence.gain_db}
            segments.append(segment)
            cursor += actual_frames
            if pause:
                _write_silence(output, pause, frame_size)
                segments.append({"sentence_id": sentence.id, "kind": "pause",
                                 "output_start_frame": cursor, "output_end_frame": cursor + pause})
                cursor += pause
    total_frames = cursor
    digest = _verify_output(path, project.audio_format, total_frames)
    return {
        "schema_version": 1,
        "status": "ok",
        "mode": mode,
        "audio_format": project.audio_format,
        "total_frames": total_frames,
        "segments": segments,
        "source_files": _sources_report(project),
        "audio_sha256": digest,
        "project_sha256": project.sha256,
    }


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class _OutputDirectory:
    """Create results in a private sibling directory and publish after success."""

    def __init__(self, output_dir):
        requested = _path(output_dir, "output directory").absolute()
        try:
            self.destination = requested.parent.resolve() / requested.name
        except (OSError, RuntimeError) as exc:
            raise EditorError(f"Cannot resolve output directory: {exc}", "invalid_path") from exc
        self.staging: Path | None = None

    def __enter__(self):
        if self.destination.exists() or self.destination.is_symlink():
            raise EditorError(f"Output destination already exists: {self.destination}", "output_exists")
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(tempfile.mkdtemp(prefix=f".{self.destination.name}.tmp-",
                                             dir=str(self.destination.parent)))
        return self

    def publish(self) -> None:
        # mkdir is an atomic no-replace reservation, including an empty
        # directory created by another process after __enter__.
        try:
            self.destination.mkdir()
        except FileExistsError as exc:
            raise EditorError(f"Output destination already exists: {self.destination}", "output_exists") from exc
        directory_stat = self.destination.stat()
        linked = []
        try:
            # Files already contain complete, validated data. Exclusive links
            # never overwrite a path; the completion manifest appears last.
            completed_last = lambda p: (p.name in {"report.json", "comparison.json"}, p.name)
            for source in sorted(self.staging.iterdir(), key=completed_last):
                target = self.destination / source.name
                stat = source.stat()
                os.link(source, target)
                linked.append((target, stat.st_dev, stat.st_ino))
        except OSError:
            try:
                current = self.destination.stat()
                same_directory = (current.st_dev, current.st_ino) == (
                    directory_stat.st_dev, directory_stat.st_ino
                )
                if same_directory:
                    for target, device, inode in linked:
                        try:
                            stat = target.lstat()
                            if (stat.st_dev, stat.st_ino) == (device, inode):
                                target.unlink()
                        except OSError:
                            pass
                    try:
                        self.destination.rmdir()
                    except OSError:
                        pass
            except OSError:
                pass
            raise
        shutil.rmtree(self.staging, ignore_errors=True)
        self.staging = None

    def __exit__(self, exc_type, exc, traceback):
        if self.staging is not None:
            shutil.rmtree(self.staging, ignore_errors=True)


def render_project(project_path, output_dir, mode: str = "edited") -> dict:
    """Assemble all sentences into a new WAV and an exact frame time map."""
    if mode not in ("baseline", "edited"):
        raise EditorError("mode must be baseline or edited", "invalid_argument")
    project = _load_project(project_path)
    try:
        with _OutputDirectory(output_dir) as transaction:
            timeline = _render_audio(project, project.sentences, mode, transaction.staging / "audio.wav")
            _assert_sources_unchanged(project)
            files = {name: str(transaction.destination / filename) for name, filename in (
                ("audio", "audio.wav"), ("timeline", "timeline.json"), ("report", "report.json"))}
            result = {
                "schema_version": 1,
                "status": "ok",
                "mode": mode,
                "audio_format": project.audio_format,
                "total_frames": timeline["total_frames"],
                "sentence_ids": [s.id for s in project.sentences],
                "audio_sha256": timeline["audio_sha256"],
                "project_sha256": project.sha256,
                "source_files": _sources_report(project),
                "files": files,
            }
            _write_json(transaction.staging / "timeline.json", timeline)
            _write_json(transaction.staging / "report.json", result)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        raise EditorError(f"Rendering failed: {exc}", "io_error") from exc
    return result


def compare_sentence(project_path, sentence_id: str, output_dir, context: int = 1, gap_ms: int = 500) -> dict:
    """Render matched before/after context and a sequential A/silence/B WAV."""
    _integer(context, "context", 0, 5)
    _integer(gap_ms, "gap_ms", 0, 10000)
    project = _load_project(project_path)
    indices = [index for index, sentence in enumerate(project.sentences) if sentence.id == sentence_id]
    if not indices:
        raise EditorError(f"Unknown sentence id: {sentence_id}", "sentence_not_found")
    index = indices[0]
    sentences = project.sentences[max(0, index - context):index + context + 1]
    gap_frames = (gap_ms * project.audio_format["sample_rate"] + 500) // 1000
    try:
        with _OutputDirectory(output_dir) as transaction:
            before_path = transaction.staging / "before.wav"
            after_path = transaction.staging / "after.wav"
            ab_path = transaction.staging / "ab.wav"
            before = _render_audio(project, sentences, "baseline", before_path)
            after = _render_audio(project, sentences, "edited", after_path)
            before_frames = before["total_frames"]
            after_frames = after["total_frames"]
            total_frames = before_frames + gap_frames + after_frames
            _check_wav_size(total_frames, project.audio_format)
            with _open_output(ab_path, project.audio_format, total_frames) as output:
                _copy_frames(output, before_path, 0, before_frames, project.audio_format)
                _write_silence(output, gap_frames, project.audio_format["channels"] * 2)
                _copy_frames(output, after_path, 0, after_frames, project.audio_format)
            ab_hash = _verify_output(ab_path, project.audio_format, total_frames)
            _assert_sources_unchanged(project)
            files = {name: str(transaction.destination / filename) for name, filename in (
                ("before", "before.wav"), ("after", "after.wav"), ("ab", "ab.wav"),
                ("comparison", "comparison.json"))}
            result = {
                "schema_version": 1,
                "status": "ok",
                "sentence_id": sentence_id,
                "sentence_ids": [s.id for s in sentences],
                "context": context,
                "audio_format": project.audio_format,
                "before_frames": before_frames,
                "after_frames": after_frames,
                "gap_frames": gap_frames,
                "a_start_frame": 0,
                "a_end_frame": before_frames,
                "b_start_frame": before_frames + gap_frames,
                "b_end_frame": total_frames,
                "total_frames": total_frames,
                "files": files,
                "sha256": {"before": before["audio_sha256"], "after": after["audio_sha256"], "ab": ab_hash},
                "source_files": _sources_report(project),
                "project_sha256": project.sha256,
                "before_timeline": before,
                "after_timeline": after,
            }
            _write_json(transaction.staging / "comparison.json", result)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        raise EditorError(f"Comparison rendering failed: {exc}", "io_error") from exc
    return result
