"""Local media import and duration-checked MP4 audio replacement.

Import decodes one selected audio stream to the editor's PCM16 format.
Muxing copies an existing H.264/HEVC picture stream and encodes a supplied
PCM16 WAV as AAC. It never cuts audio, stretches picture or updates scenes.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import shutil
import stat
import subprocess

from .editing import (
    EditorError, MAX_WAV_DATA_BYTES, _OutputDirectory, _check_format,
    _integer, _number, _path, _probe, _sha256, _write_json,
)


_MEDIA_FORMATS = "wav,mp3,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,aiff,au"
_MAX_PROBE_BYTES = 8 * 1024 * 1024
_MAX_SRT_BYTES = 4 * 1024 * 1024
_SRT_TIME = re.compile(
    r"^(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})\s+-->\s+"
    r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})$"
)


def _local_file(value, label: str) -> Path:
    if isinstance(value, str) and re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value):
        # Windows drive letters remain legitimate local paths on Windows.
        if not re.match(r"^[A-Za-z]:[\\/]", value):
            raise EditorError(f"{label} must be a local file, not a URL or protocol", "invalid_path")
    try:
        path = _path(value, label).resolve(strict=True)
        if not stat.S_ISREG(path.stat().st_mode):
            raise EditorError(f"{label} must be a regular file: {path}", "invalid_path")
        return path
    except EditorError:
        raise
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot resolve {label}: {exc}", "invalid_path") from exc


def _tool(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise EditorError(f"{name} was not found on PATH", f"{name}_not_found")
    return executable


def _run(command: list[str], timeout: float, tool: str, capture: bool = False) -> str:
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise EditorError(f"{tool} exceeded {timeout:g} seconds", f"{tool}_timeout") from exc
    except OSError as exc:
        raise EditorError(f"Cannot execute {tool}: {exc}", f"{tool}_failed") from exc
    if result.returncode:
        detail = (result.stderr or "").strip()[:2048]
        raise EditorError(f"{tool} exited with status {result.returncode}: {detail}", f"{tool}_failed")
    return result.stdout or ""


def _probe_media(path: Path, timeout: float) -> dict:
    text = _run([
        _tool("ffprobe"), "-v", "error", "-protocol_whitelist", "file",
        "-format_whitelist", _MEDIA_FORMATS,
        "-show_entries",
        "format=format_name,duration,start_time:"
        "stream=index,codec_type,codec_name,duration,duration_ts,time_base,start_time,sample_rate,channels:"
        "stream_disposition=attached_pic",
        "-of", "json", str(path),
    ], timeout, "ffprobe", capture=True)
    if len(text.encode("utf-8")) > _MAX_PROBE_BYTES:
        raise EditorError("Media metadata exceeds the supported size", "invalid_media")
    try:
        report = json.loads(text)
    except ValueError as exc:
        raise EditorError("FFprobe returned malformed metadata", "invalid_media") from exc
    if not isinstance(report, dict) or not isinstance(report.get("streams"), list):
        raise EditorError("FFprobe did not return a stream list", "invalid_media")
    if any(not isinstance(stream, dict) or type(stream.get("index")) is not int
           for stream in report["streams"]):
        raise EditorError("FFprobe returned an invalid stream record", "invalid_media")
    return report


def _finite_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _duration(stream: dict, document: dict) -> tuple[float, str]:
    duration = _finite_float(stream.get("duration"))
    if duration is not None and duration > 0:
        return duration, "stream"
    try:
        duration = float(int(stream["duration_ts"]) * Fraction(stream["time_base"]))
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        duration = None
    if duration is not None and math.isfinite(duration) and duration > 0:
        return duration, "stream_time_base"
    duration = _finite_float(document.get("format", {}).get("duration"))
    if duration is not None and duration > 0:
        return duration, "container_fallback"
    raise EditorError("Cannot establish a finite positive media duration", "invalid_media")


def _assert_unchanged(inputs: dict[Path, str]) -> None:
    for path, digest in inputs.items():
        if _sha256(path) != digest:
            raise EditorError(f"Input changed during media processing: {path}", "source_changed")


def _input_options(path: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-format_whitelist", _MEDIA_FORMATS,
            "-err_detect", "explode", "-i", str(path)]


def _ffmpeg_prefix() -> list[str]:
    return [_tool("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-xerror", "-threads", "1", "-filter_threads", "1"]


def import_audio(input_path, output_dir, sample_rate: int = 48000, channels: int = 2,
                 audio_stream: int = 0, timeout: float = 120.0) -> dict:
    """Decode one local audio-stream ordinal into a new PCM16 WAV project asset."""
    audio_format = _check_format({"sample_rate": sample_rate, "channels": channels, "sample_width": 2})
    _integer(audio_stream, "audio_stream", 0)
    timeout = _number(timeout, "timeout", 0.1, 3600.0)
    path = _local_file(input_path, "input media")
    original_hash = _sha256(path)
    metadata = _probe_media(path, timeout)
    streams = [stream for stream in metadata["streams"] if stream.get("codec_type") == "audio"]
    if not streams:
        raise EditorError("Input has no audio stream", "no_audio_stream")
    if audio_stream >= len(streams):
        raise EditorError(f"audio_stream {audio_stream} is outside {len(streams)} available streams",
                          "invalid_audio_stream")
    selected = streams[audio_stream]
    try:
        with _OutputDirectory(output_dir) as transaction:
            output_path = transaction.staging / "audio.wav"
            _run([
                *_ffmpeg_prefix(), *_input_options(path), "-map", f"0:{selected['index']}",
                "-vn", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                "-ar", str(sample_rate), "-ac", str(channels), "-c:a", "pcm_s16le",
                "-f", "wav", "-rf64", "never", "-fs", str(MAX_WAV_DATA_BYTES),
                "-n", str(output_path),
            ], timeout, "ffmpeg")
            if output_path.stat().st_size >= MAX_WAV_DATA_BYTES:
                raise EditorError("Imported audio reached the RIFF output size cap", "output_too_large")
            output = _probe(output_path)
            if output.frames == 0 or output.audio_format != audio_format:
                raise EditorError("Imported WAV has empty data or an unexpected format", "invalid_audio")
            _assert_unchanged({path: original_hash})
            report = {
                "schema_version": 1, "status": "ok", "operation": "import_audio",
                "input": {"path": str(path), "sha256": original_hash,
                          "format_name": metadata.get("format", {}).get("format_name"),
                          "audio_stream": audio_stream, "audio_stream_index": selected["index"],
                          "audio_codec": selected.get("codec_name")},
                "audio_format": audio_format, "duration_frames": output.frames,
                "duration_seconds": output.frames / sample_rate, "audio_sha256": output.sha256,
                "files": {"audio": str(transaction.destination / "audio.wav"),
                          "report": str(transaction.destination / "report.json")},
            }
            _write_json(transaction.staging / "report.json", report)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, ValueError) as exc:
        raise EditorError(f"Audio import failed: {exc}", "io_error") from exc
    return report


def _subtitle_end(path: Path) -> float:
    with path.open("rb") as source:
        data = source.read(_MAX_SRT_BYTES + 1)
    if len(data) > _MAX_SRT_BYTES:
        raise EditorError("Subtitle file exceeds 4 MiB", "invalid_subtitles")
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").strip()
    except UnicodeError as exc:
        raise EditorError("Subtitles must use UTF-8 SRT", "invalid_subtitles") from exc
    if not text or "\0" in text or "\r" in text:
        raise EditorError("Subtitles must be a nonempty UTF-8 SRT file", "invalid_subtitles")
    previous_start = -1
    last_end = 0
    for block in re.split(r"\n[ \t]*\n+", text):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit() or not any(s.strip() for s in lines[2:]):
            raise EditorError("Malformed SRT cue", "invalid_subtitles")
        match = _SRT_TIME.fullmatch(lines[1].strip())
        if not match:
            raise EditorError("SRT cues need HH:MM:SS,mmm timestamps", "invalid_subtitles")
        values = [int(part) for part in match.groups()]
        start = ((values[0] * 60 + values[1]) * 60 + values[2]) * 1000 + values[3]
        end = ((values[4] * 60 + values[5]) * 60 + values[6]) * 1000 + values[7]
        if start < previous_start or end <= start:
            raise EditorError("SRT cues must have positive durations and ordered starts", "invalid_subtitles")
        previous_start, last_end = start, max(last_end, end)
    return last_end / 1000.0


def mux_video(video_path, audio_path, output_dir, subtitles_path=None,
              duration_tolerance_ms: float = 100, timeout: float = 120.0) -> dict:
    """Replace movie audio without altering picture timing or silently truncating.

The first nonattached H.264/HEVC video stream is copied. The supplied WAV
must already match picture duration. Optional SRT becomes a selectable text
track, not burned-in captions. Existing audio/subtitle/data tracks are omitted.
"""
    timeout = _number(timeout, "timeout", 0.1, 3600.0)
    tolerance_ms = _number(duration_tolerance_ms, "duration_tolerance_ms", 0.0, 1000.0)
    tolerance = tolerance_ms / 1000.0
    video = _local_file(video_path, "video input")
    audio = _local_file(audio_path, "edited PCM16 WAV")
    inputs = {video: _sha256(video), audio: _sha256(audio)}
    source_audio = _probe(audio)
    if source_audio.frames == 0:
        raise EditorError("Edited WAV is empty", "invalid_audio")
    source_audio_seconds = source_audio.frames / source_audio.audio_format["sample_rate"]
    metadata = _probe_media(video, timeout)
    pictures = [stream for stream in metadata["streams"]
                if stream.get("codec_type") == "video"
                and not stream.get("disposition", {}).get("attached_pic", 0)]
    if not pictures:
        raise EditorError("Input has no movie picture stream", "no_video_stream")
    picture = pictures[0]
    if picture.get("codec_name") not in ("h264", "hevc"):
        raise EditorError("MP4 picture copy supports H.264 or HEVC; transcode picture separately",
                          "unsupported_video_codec")
    source_video_seconds, duration_source = _duration(picture, metadata)
    start = _finite_float(picture.get("start_time", metadata.get("format", {}).get("start_time", 0)))
    if start is None or abs(start) > 0.1:
        raise EditorError("Video timestamps must start within 100 ms of zero; conform the movie first",
                          "nonzero_video_start")
    if abs(source_video_seconds - source_audio_seconds) > tolerance + 1e-9:
        raise EditorError(
            f"Picture is {source_video_seconds:.6f}s and edited audio is {source_audio_seconds:.6f}s. "
            "Conform picture timing separately; audio will not be cut or padded to fit.",
            "duration_mismatch",
        )
    subtitles = None
    if subtitles_path is not None:
        subtitles = _local_file(subtitles_path, "SRT subtitles")
        inputs[subtitles] = _sha256(subtitles)
        if _subtitle_end(subtitles) > min(source_video_seconds, source_audio_seconds) + 0.001:
            raise EditorError("Subtitle cues extend past picture or edited audio", "subtitle_out_of_range")
    try:
        with _OutputDirectory(output_dir) as transaction:
            output_path = transaction.staging / "video.mp4"
            command = [*_ffmpeg_prefix(), *_input_options(video), *_input_options(audio)]
            if subtitles is not None:
                command.extend(["-protocol_whitelist", "file", "-f", "srt", "-i", str(subtitles)])
            command.extend(["-map", f"0:{picture['index']}", "-map", "1:a:0"])
            if subtitles is not None:
                command.extend(["-map", "2:s:0", "-c:s", "mov_text"])
            command.extend(["-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy",
                            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                            "-f", "mp4", "-n", str(output_path)])
            _run(command, timeout, "ffmpeg")
            output_metadata = _probe_media(output_path, timeout)
            output_video = [s for s in output_metadata["streams"] if s.get("codec_type") == "video"]
            output_audio = [s for s in output_metadata["streams"] if s.get("codec_type") == "audio"]
            output_subtitles = [s for s in output_metadata["streams"] if s.get("codec_type") == "subtitle"]
            expected_streams = 2 + int(subtitles is not None)
            if (len(output_metadata["streams"]) != expected_streams or len(output_video) != 1
                    or len(output_audio) != 1 or len(output_subtitles) != int(subtitles is not None)
                    or output_video[0].get("codec_name") != picture["codec_name"]
                    or output_audio[0].get("codec_name") != "aac"
                    or any(s.get("codec_name") != "mov_text" for s in output_subtitles)):
                raise EditorError("Muxed MP4 does not contain the requested streams", "output_validation_failed")
            output_video_seconds, _ = _duration(output_video[0], output_metadata)
            output_audio_seconds, _ = _duration(output_audio[0], output_metadata)
            output_video_start = _finite_float(output_video[0].get("start_time", 0))
            output_audio_start = _finite_float(output_audio[0].get("start_time", 0))
            # Permit at most one AAC frame for codec/container rounding in the
            # audio duration check; this does not relax the input timing gate.
            audio_tolerance = max(tolerance, 1024 / source_audio.audio_format["sample_rate"])
            if (abs(output_video_seconds - source_video_seconds) > tolerance + 1e-6
                    or abs(output_audio_seconds - source_audio_seconds) > audio_tolerance + 1e-6
                    or output_video_start is None or output_audio_start is None
                    or abs(output_video_start) > 0.1 or abs(output_audio_start) > 0.1):
                raise EditorError("Muxed stream durations differ from the supplied media",
                                  "output_validation_failed")
            _run([*_ffmpeg_prefix(), *_input_options(output_path), "-map", "0:v:0", "-map", "0:a:0",
                  "-f", "null", "-"], timeout, "ffmpeg")
            _assert_unchanged(inputs)
            report_inputs = {"video": {"path": str(video), "sha256": inputs[video],
                                      "video_stream_index": picture["index"]},
                             "audio": {"path": str(audio), "sha256": inputs[audio]}}
            if subtitles is not None:
                report_inputs["subtitles"] = {"path": str(subtitles), "sha256": inputs[subtitles]}
            report = {
                "schema_version": 1, "status": "ok", "operation": "mux_video", "inputs": report_inputs,
                "duration_tolerance_ms": tolerance_ms, "input_video_seconds": source_video_seconds,
                "input_video_start_seconds": start,
                "input_video_duration_source": duration_source, "input_audio_seconds": source_audio_seconds,
                "output": {"video_codec": output_video[0]["codec_name"], "audio_codec": "aac",
                           "video_seconds": output_video_seconds, "audio_seconds": output_audio_seconds,
                           "video_start_seconds": output_video_start, "audio_start_seconds": output_audio_start,
                           "subtitle_count": len(output_subtitles), "decode_verified": True,
                           "audio_duration_tolerance_ms": audio_tolerance * 1000},
                "video_sha256": _sha256(output_path),
                "files": {"video": str(transaction.destination / "video.mp4"),
                          "report": str(transaction.destination / "report.json")},
            }
            _write_json(transaction.staging / "report.json", report)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, ValueError) as exc:
        raise EditorError(f"Video mux failed: {exc}", "io_error") from exc
    return report
