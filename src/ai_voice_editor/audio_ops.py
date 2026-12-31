"""Explicit pitch and crossfade primitives producing replacement PCM WAVs.

These operations never modify a project's sentence layout automatically.
Pitch uses a local FFmpeg rubberband filter; crossfades require an explicit
overlap and mark their mixed region for listening review.
"""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import wave

from .editing import (
    CHUNK_FRAMES, EditorError, _Clip, _OutputDirectory, _check_wav_size,
    _copy_frames, _gain_clip, _open_output, _path, _probe, _scale_samples,
    _sha256, _verify_output, _write_json,
)


def _number(value, name: str, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float):
        raise EditorError(f"{name} must be a finite number from {minimum} through {maximum}",
                          "invalid_argument")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise EditorError(f"{name} is outside its supported range", "invalid_argument") from exc
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise EditorError(f"{name} must be from {minimum} through {maximum}", "invalid_argument")
    return result


def _audio(path):
    try:
        resolved = _path(path, "audio input").resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot resolve audio input: {exc}", "io_error") from exc
    source = _probe(resolved)
    if source.frames < 1:
        raise EditorError("Audio input must contain at least one PCM frame", "invalid_audio")
    return source


def _unchanged(*sources) -> None:
    for source in sources:
        if _sha256(source.path) != source.sha256:
            raise EditorError(f"Source changed during processing: {source.path}", "source_changed")


def _source_description(source) -> dict:
    return {"path": str(source.path), "sha256": source.sha256,
            "duration_frames": source.frames, "audio_format": source.audio_format}


def _rubberband_executable(timeout: float) -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise EditorError("FFmpeg is required for pitch shifting", "ffmpeg_not_found")
    try:
        result = subprocess.run([executable, "-hide_banner", "-h", "filter=rubberband"],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=min(timeout, 10.0),
                                check=False)
    except subprocess.TimeoutExpired as exc:
        raise EditorError("FFmpeg filter inspection timed out", "ffmpeg_timeout") from exc
    except OSError as exc:
        raise EditorError(f"Cannot inspect FFmpeg: {exc}", "ffmpeg_failed") from exc
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    if result.returncode != 0 and "Unknown filter" not in combined:
        raise EditorError("FFmpeg filter inspection failed", "ffmpeg_failed")
    if re.search(r"(?m)^Filter rubberband\s*$", combined) is None:
        raise EditorError("This FFmpeg build does not expose the rubberband filter",
                          "ffmpeg_filter_missing")
    return executable


def _pitch_pcm(source, output_path: Path, temporary: Path, pitch_factor: float,
               gain_db: float, timeout: float) -> int:
    executable = _rubberband_executable(timeout)
    fmt = source.audio_format
    raw = temporary / "pitch.f32le"
    log = temporary / "ffmpeg.log"
    raw_frame_size = fmt["channels"] * 4
    # tempo=1 should retain duration approximately. A size cap is a failure
    # boundary, not a trim operation to impose an exact requested duration.
    raw_limit = (source.frames + 2 * fmt["sample_rate"]) * raw_frame_size
    command = [
        executable, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-threads", "1", "-filter_threads", "1", "-protocol_whitelist", "file",
        "-f", "wav", "-i", str(source.path), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-af", f"rubberband=tempo=1:pitch={pitch_factor:.17g}:formant=preserved",
        "-ar", str(fmt["sample_rate"]), "-ac", str(fmt["channels"]),
        "-c:a", "pcm_f32le", "-f", "f32le", "-fs", str(raw_limit), "-y", str(raw),
    ]
    try:
        with log.open("wb") as error_stream:
            process = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=error_stream, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise EditorError(f"Pitch processing exceeded {timeout:g} seconds", "ffmpeg_timeout") from exc
    except OSError as exc:
        raise EditorError(f"Cannot execute FFmpeg: {exc}", "ffmpeg_failed") from exc
    if process.returncode != 0:
        with log.open("rb") as error_stream:
            detail = error_stream.read(2048).decode("utf-8", errors="replace").strip()
        raise EditorError(f"Pitch processing failed with status {process.returncode}: {detail}",
                          "ffmpeg_failed")
    try:
        info = raw.lstat()
    except OSError as exc:
        raise EditorError("FFmpeg did not produce pitch output", "invalid_audio") from exc
    if not stat.S_ISREG(info.st_mode) or not info.st_size or info.st_size % raw_frame_size:
        raise EditorError("Pitch output is missing, nonregular or has incomplete frames", "invalid_audio")
    if info.st_size >= raw_limit:
        raise EditorError("Pitch output reached its temporary size limit", "output_too_large")
    actual_frames = info.st_size // raw_frame_size
    _check_wav_size(actual_frames, fmt)
    scale = 32768.0 * 10.0 ** (gain_db / 20.0)
    with raw.open("rb") as input_stream, _open_output(output_path, fmt, actual_frames) as output:
        remaining = actual_frames
        while remaining:
            count = min(CHUNK_FRAMES, remaining)
            data = input_stream.read(count * raw_frame_size)
            if len(data) != count * raw_frame_size:
                raise EditorError("Pitch output became truncated", "invalid_audio")
            output.writeframesraw(_scale_samples(data, "f", scale))
            remaining -= count
    _verify_output(output_path, fmt, actual_frames)
    return actual_frames


def shift_pitch(input_path, output_dir, semitones, gain_db=0.0, timeout=120.0) -> dict:
    """Shift a whole PCM16 WAV by -6..6 semitones, with explicit headroom."""
    amount = _number(semitones, "semitones", -6.0, 6.0)
    gain = _number(gain_db, "gain_db", -24.0, 0.0)
    limit = _number(timeout, "timeout", 0.1, 600.0)
    source = _audio(input_path)
    factor = 2.0 ** (amount / 12.0)
    try:
        with _OutputDirectory(output_dir) as transaction:
            path = transaction.staging / "audio.wav"
            if amount == 0.0 and gain == 0.0:
                with _open_output(path, source.audio_format, source.frames) as output:
                    _copy_frames(output, source.path, 0, source.frames, source.audio_format)
                frames, backend = source.frames, "pcm_copy"
            elif amount == 0.0:
                frames = _gain_clip(_Clip(source, 0, source.frames), path, source.audio_format, gain)
                backend = "pcm_gain"
            else:
                with tempfile.TemporaryDirectory(prefix=".pitch-", dir=str(transaction.staging)) as work:
                    frames = _pitch_pcm(source, path, Path(work), factor, gain, limit)
                backend = "ffmpeg_rubberband"
            digest = _verify_output(path, source.audio_format, frames)
            _unchanged(source)
            result = {
                "schema_version": 1, "status": "ok", "operation": "shift_pitch",
                "audio_format": source.audio_format, "input_frames": source.frames,
                "output_frames": frames, "duration_seconds": frames / source.audio_format["sample_rate"],
                "semitones": amount, "pitch_factor": factor, "gain_db": gain,
                "backend": backend, "formant_preservation_requested": amount != 0.0,
                "duration_policy": "measured_without_trim_or_padding", "review_required": True,
                "source": _source_description(source), "audio_sha256": digest,
                "files": {"audio": str(transaction.destination / "audio.wav"),
                          "report": str(transaction.destination / "report.json")},
            }
            _write_json(transaction.staging / "report.json", result)
            transaction.publish()
            return result
    except EditorError:
        raise
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        raise EditorError(f"Pitch processing failed: {exc}", "io_error") from exc


def _read_overlap(source, start: int, frames: int) -> array:
    fmt = source.audio_format
    with wave.open(str(source.path), "rb") as stream:
        actual = {"sample_rate": stream.getframerate(), "channels": stream.getnchannels(),
                  "sample_width": stream.getsampwidth()}
        if actual != fmt or stream.getcomptype() != "NONE":
            raise EditorError("Crossfade source format changed", "source_changed")
        stream.setpos(start)
        data = stream.readframes(frames)
    if len(data) != frames * fmt["channels"] * 2:
        raise EditorError("Crossfade source is truncated", "invalid_audio")
    values = array("h", data)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def _rounded_ratio(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    twice = remainder * 2
    return quotient + (twice > denominator or (twice == denominator and quotient % 2 != 0))


def crossfade_audio(left_path, right_path, output_dir, overlap_ms) -> dict:
    """Join two same-format WAVs with an explicitly selected linear overlap."""
    if type(overlap_ms) is not int or not 1 <= overlap_ms <= 250:
        raise EditorError("overlap_ms must be an integer from 1 through 250", "invalid_argument")
    left, right = _audio(left_path), _audio(right_path)
    if left.audio_format != right.audio_format:
        raise EditorError("Crossfade inputs must use the same PCM16 format", "format_mismatch")
    fmt = left.audio_format
    overlap = (overlap_ms * fmt["sample_rate"] + 500) // 1000
    if overlap > min(left.frames, right.frames):
        raise EditorError("Crossfade overlap must fit completely inside both inputs", "invalid_argument")
    frames = left.frames + right.frames - overlap
    _check_wav_size(frames, fmt)
    prefix = left.frames - overlap
    try:
        with _OutputDirectory(output_dir) as transaction:
            path = transaction.staging / "audio.wav"
            left_values = _read_overlap(left, prefix, overlap)
            right_values = _read_overlap(right, 0, overlap)
            mixed = array("h")
            denominator = overlap - 1
            for index in range(overlap):
                for channel in range(fmt["channels"]):
                    offset = index * fmt["channels"] + channel
                    value = _rounded_ratio(left_values[offset] * (denominator - index) +
                                           right_values[offset] * index, denominator)
                    mixed.append(value)
            if sys.byteorder != "little":
                mixed.byteswap()
            with _open_output(path, fmt, frames) as output:
                _copy_frames(output, left.path, 0, prefix, fmt)
                output.writeframesraw(mixed.tobytes())
                _copy_frames(output, right.path, overlap, right.frames - overlap, fmt)
            digest = _verify_output(path, fmt, frames)
            _unchanged(left, right)
            sources = {"left": _source_description(left), "right": _source_description(right)}
            segments = []
            if prefix:
                segments.append({"kind": "copy", "source": "left", "source_start_frame": 0,
                                 "source_end_frame": prefix, "output_start_frame": 0,
                                 "output_end_frame": prefix})
            segments.append({"kind": "crossfade", "curve": "linear",
                             "output_start_frame": prefix, "output_end_frame": left.frames,
                             "inputs": [
                                 {"source": "left", "start_frame": prefix, "end_frame": left.frames},
                                 {"source": "right", "start_frame": 0, "end_frame": overlap},
                             ], "weights": "left:1->0; right:0->1, inclusive endpoints"})
            if right.frames > overlap:
                segments.append({"kind": "copy", "source": "right", "source_start_frame": overlap,
                                 "source_end_frame": right.frames, "output_start_frame": left.frames,
                                 "output_end_frame": frames})
            join_map = {"schema_version": 1, "operation": "crossfade_audio",
                        "timeline_kind": "standalone_join_map", "audio_format": fmt,
                        "total_frames": frames, "overlap_frames": overlap,
                        "segments": segments, "sources": sources, "review_required": True}
            result = {
                "schema_version": 1, "status": "ok", "operation": "crossfade_audio",
                "audio_format": fmt, "overlap_ms": overlap_ms, "overlap_frames": overlap,
                "total_frames": frames, "duration_seconds": frames / fmt["sample_rate"],
                "audio_sha256": digest, "review_required": True,
                "review_reason": "Overlapped spoken audio can mask or duplicate words",
                "sources": sources,
                "files": {"audio": str(transaction.destination / "audio.wav"),
                          "join_map": str(transaction.destination / "join_map.json"),
                          "report": str(transaction.destination / "report.json")},
            }
            _write_json(transaction.staging / "join_map.json", join_map)
            _write_json(transaction.staging / "report.json", result)
            transaction.publish()
            return result
    except EditorError:
        raise
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        raise EditorError(f"Crossfade failed: {exc}", "io_error") from exc
