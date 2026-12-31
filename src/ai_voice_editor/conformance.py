"""Conform picture timing to a pair of measured narration timelines.

Only picture is retimed or held. The complete edited WAV is supplied to the
media muxer unchanged. Frame boundaries use cumulative ceilings, so picture
covers every audio sample and rounding does not accumulate across sentences.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import tempfile
import time

from .editing import EditorError, _OutputDirectory, _integer, _number, _probe, _sha256, _write_json
from .media import (
    _MEDIA_FORMATS, _assert_unchanged, _duration, _ffmpeg_prefix, _finite_float,
    _input_options, _local_file, _probe_media, _run, _tool, mux_video,
)
from .subtitles import read_timeline


MAX_SEGMENTS = 2000
MAX_ENCODED_BYTES = 4 * 1024 * 1024 * 1024


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining < 0.1:
        raise EditorError("Video conformance exceeded its processing time budget", "conform_timeout")
    return remaining


def _video_frame(audio_frame: int, sample_rate: int, fps: int) -> int:
    return (audio_frame * fps + sample_rate - 1) // sample_rate


def _seconds(frames: int, sample_rate: int) -> str:
    return f"{frames / sample_rate:.12f}"


def _association(baseline: dict, edited: dict) -> None:
    if baseline["mode"] != "baseline" or edited["mode"] != "edited":
        raise EditorError("Conformance needs a baseline timeline and an edited timeline", "timeline_mismatch")
    if (baseline["project_sha256"] != edited["project_sha256"]
            or baseline["audio_format"] != edited["audio_format"]
            or baseline["source_files"] != edited["source_files"]):
        raise EditorError("Timeline project, audio format or source identities differ", "timeline_mismatch")
    original = [s for s in baseline["segments"] if s["kind"] == "speech"]
    changed = [s for s in edited["segments"] if s["kind"] == "speech"]
    keys = ("sentence_id", "original_source_path", "original_start_frame", "original_end_frame")
    if [tuple(s[k] for k in keys) for s in original] != [tuple(s[k] for k in keys) for s in changed]:
        raise EditorError("Timeline sentences are reordered or have different original ranges", "timeline_mismatch")
    if len(baseline["segments"]) > MAX_SEGMENTS or len(edited["segments"]) > MAX_SEGMENTS:
        raise EditorError(f"Conformance supports at most {MAX_SEGMENTS} segments per timeline", "too_many_segments")


def _plan(baseline: dict, edited: dict, fps: int) -> tuple[list[dict], list[dict], list[str]]:
    rate = edited["audio_format"]["sample_rate"]
    originals = {(s["sentence_id"], s["kind"]): s for s in baseline["segments"]}
    revised = {(s["sentence_id"], s["kind"]): s for s in edited["segments"]}
    result, warnings = [], []
    for segment in edited["segments"]:
        first, last = segment["output_start_frame"], segment["output_end_frame"]
        video_first, video_last = _video_frame(first, rate, fps), _video_frame(last, rate, fps)
        count = video_last - video_first
        original = originals.get((segment["sentence_id"], segment["kind"]))
        action = "retime_speech" if segment["kind"] == "speech" else "retime_pause" if original else "hold"
        if count == 0:
            if segment["kind"] == "speech":
                raise EditorError(f"Speech {segment['sentence_id']} has no picture frame at {fps} fps",
                                  "segment_too_short")
            warnings.append(f"Pause after {segment['sentence_id']} rounds to zero picture frames")
            action = "drop_quantized_pause"
        result.append({
            "sentence_id": segment["sentence_id"], "kind": segment["kind"], "action": action,
            "baseline_start_frame": original["output_start_frame"] if original else None,
            "baseline_end_frame": original["output_end_frame"] if original else None,
            "output_audio_start_frame": first, "output_audio_end_frame": last,
            "output_video_start_frame": video_first, "output_video_end_frame": video_last,
            "video_frame_count": count,
            "start_quantization_error_seconds": float(Fraction(video_first, fps) - Fraction(first, rate)),
            "end_quantization_error_seconds": float(Fraction(video_last, fps) - Fraction(last, rate)),
        })
    removed = [{"sentence_id": s["sentence_id"], "baseline_start_frame": s["output_start_frame"],
                "baseline_end_frame": s["output_end_frame"]}
               for s in baseline["segments"]
               if s["kind"] == "pause" and (s["sentence_id"], "pause") not in revised]
    return result, removed, warnings


def _picture_metadata(path: Path, stream_index: int, deadline: float) -> dict:
    result = _run([
        _tool("ffprobe"), "-v", "error", "-protocol_whitelist", "file",
        "-format_whitelist", _MEDIA_FORMATS, "-select_streams", str(stream_index),
        "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,duration,start_time,avg_frame_rate",
        "-of", "json", str(path),
    ], _remaining(deadline), "ffprobe", capture=True)
    try:
        streams = json.loads(result)["streams"]
    except (KeyError, TypeError, ValueError) as exc:
        raise EditorError("Cannot read picture metadata", "invalid_media") from exc
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise EditorError("Expected exactly one selected picture stream", "invalid_media")
    return streams[0]


def _check_picture(path: Path, frames: int, fps: int, shape: tuple[int, int], deadline: float) -> dict:
    metadata = _picture_metadata(path, 0, deadline)
    try:
        measured_frames = int(metadata["nb_frames"])
        frame_rate = Fraction(metadata["avg_frame_rate"])
        duration = float(metadata["duration"])
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        raise EditorError("Output picture has no measurable frame count or timing", "output_validation_failed") from exc
    if (metadata.get("codec_name") != "h264" or measured_frames != frames or frame_rate != fps
            or (metadata.get("width"), metadata.get("height")) != shape
            or not math.isfinite(duration) or abs(duration - frames / fps) > 0.0001):
        raise EditorError("Conformed picture frame count, dimensions or duration do not match the plan",
                          "output_validation_failed")
    if path.stat().st_size >= MAX_ENCODED_BYTES:
        raise EditorError("Encoded picture reached its 4 GiB size limit", "output_too_large")
    return metadata


def _encode_chunk(video: Path, stream_index: int, plan: dict, path: Path,
                  previous_speech: tuple[Path, int] | None, rate: int, fps: int,
                  byte_budget: int, deadline: float) -> None:
    count = plan["video_frame_count"]
    if plan["action"] == "hold":
        if previous_speech is None:
            raise EditorError("Inserted pause has no preceding picture to hold", "timeline_mismatch")
        previous_path, previous_frames = previous_speech
        command = [*_ffmpeg_prefix(), *_input_options(previous_path), "-map", "0:v:0"]
        filters = (f"trim=start_frame={previous_frames - 1}:end_frame={previous_frames},"
                   f"setpts=PTS-STARTPTS,fps=fps={fps},tpad=stop_mode=clone:stop={count},"
                   f"trim=end_frame={count},setpts=N/({fps}*TB),format=yuv420p")
    else:
        first, last = plan["baseline_start_frame"], plan["baseline_end_frame"]
        # Seek close to the range rather than repeatedly decoding a long movie
        # from its beginning. FFmpeg accurate-seek timestamps are relative to
        # this input seek, so trim retains the requested baseline interval.
        seek = max(0, first - 2 * rate)
        scale = Fraction(count * rate, fps * (last - first))
        command = [*_ffmpeg_prefix(), "-ss", _seconds(seek, rate), *_input_options(video),
                   "-map", f"0:{stream_index}"]
        filters = (f"trim=start={_seconds(first - seek, rate)}:end={_seconds(last - seek, rate)},"
                   f"setpts=(PTS-STARTPTS)*{scale.numerator}/{scale.denominator},"
                   f"fps=fps={fps}:round=near,tpad=stop_mode=clone:stop={count},"
                   f"trim=end_frame={count},setpts=N/({fps}*TB),format=yuv420p")
    command.extend([
        "-vf", filters, "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "1",
        "-bf", "0", "-g", str(fps * 2), "-pix_fmt", "yuv420p", "-r", str(fps),
        "-frames:v", str(count), "-video_track_timescale", str(fps * 1024),
        "-fs", str(byte_budget), "-f", "mp4", "-n", str(path),
    ])
    _run(command, _remaining(deadline), "ffmpeg")


def conform_video(video_path, audio_path, baseline_timeline_path, edited_timeline_path,
                  output_dir, subtitles_path=None, fps: int = 30, timeout: float = 120.0) -> dict:
    """Render picture at measured edited times, then mux the entire edited WAV.

The caller associates the baseline timeline with the supplied video. The
function verifies durations and timeline/source identities, not scene meaning.
The timeout is a total processing budget, not a per-segment allowance.
"""
    _integer(fps, "fps", 1, 60)
    timeout = _number(timeout, "timeout", 0.1, 3600.0)
    deadline = time.monotonic() + timeout
    video = _local_file(video_path, "video input")
    audio = _local_file(audio_path, "edited PCM16 WAV")
    baseline_path = _local_file(baseline_timeline_path, "baseline timeline")
    edited_path = _local_file(edited_timeline_path, "edited timeline")
    inputs = {path: _sha256(path) for path in (video, audio, baseline_path, edited_path)}
    subtitles = _local_file(subtitles_path, "SRT subtitles") if subtitles_path is not None else None
    if subtitles is not None:
        inputs[subtitles] = _sha256(subtitles)
    baseline, edited = read_timeline(baseline_path), read_timeline(edited_path)
    _association(baseline, edited)
    source_audio = _probe(audio)
    if (source_audio.audio_format != edited["audio_format"] or source_audio.frames != edited["total_frames"]
            or source_audio.sha256 != edited["audio_sha256"]):
        raise EditorError("Edited WAV does not match the measured timeline's format, length and hash",
                          "audio_timeline_mismatch")
    rate = edited["audio_format"]["sample_rate"]
    metadata = _probe_media(video, _remaining(deadline))
    pictures = [s for s in metadata["streams"] if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic", 0)]
    if not pictures:
        raise EditorError("Input has no movie picture stream", "no_video_stream")
    picture = pictures[0]
    video_seconds, duration_source = _duration(picture, metadata)
    start = _finite_float(picture.get("start_time", metadata.get("format", {}).get("start_time", 0)))
    if (start is None or abs(start) > 0.1
            or abs(video_seconds - baseline["total_frames"] / rate) > 0.1000001):
        raise EditorError("Video duration or start does not match the supplied baseline timeline",
                          "video_timeline_mismatch")
    source_picture = _picture_metadata(video, picture["index"], deadline)
    shape = (source_picture.get("width"), source_picture.get("height"))
    if any(type(value) is not int or value < 2 or value % 2 for value in shape):
        raise EditorError("H.264 conformance requires positive even picture dimensions",
                          "unsupported_video_dimensions")
    plan, deleted_pauses, warnings = _plan(baseline, edited, fps)
    total_video_frames = _video_frame(edited["total_frames"], rate, fps)
    if total_video_frames < 1:
        raise EditorError("Edited timeline is shorter than a picture frame", "segment_too_short")
    try:
        with _OutputDirectory(output_dir) as transaction:
            with tempfile.TemporaryDirectory(prefix=".conform-", dir=str(transaction.staging)) as temporary:
                work = Path(temporary)
                chunks = []
                accumulated_bytes = 0
                previous_speech = None
                for index, segment in enumerate(plan):
                    count = segment["video_frame_count"]
                    if not count:
                        continue
                    path = work / f"chunk-{index:06d}.mp4"
                    budget = MAX_ENCODED_BYTES - accumulated_bytes
                    if budget < 4096:
                        raise EditorError("Picture chunks reached their aggregate 4 GiB limit", "output_too_large")
                    _encode_chunk(video, picture["index"], segment, path, previous_speech,
                                  rate, fps, budget, deadline)
                    if path.stat().st_size >= budget:
                        raise EditorError("Picture chunk reached its remaining byte budget", "output_too_large")
                    _check_picture(path, count, fps, shape, deadline)
                    accumulated_bytes += path.stat().st_size
                    chunks.append((path, count))
                    if segment["kind"] == "speech":
                        previous_speech = (path, count)
                concat_path = work / "chunks.ffconcat"
                concat_path.write_text("ffconcat version 1.0\n" + "".join(
                    f"file '{path.name}'\nduration {count / fps:.12f}\n" for path, count in chunks
                ), encoding="utf-8")
                conformed = work / "picture.mp4"
                _run([*_ffmpeg_prefix(), "-protocol_whitelist", "file", "-safe", "1", "-f", "concat",
                      "-i", str(concat_path), "-map", "0:v:0", "-c:v", "copy", "-an", "-sn", "-dn",
                      "-map_metadata", "-1", "-map_chapters", "-1", "-video_track_timescale", str(fps * 1024),
                      "-movflags", "+faststart", "-fs", str(MAX_ENCODED_BYTES), "-n", str(conformed)],
                     _remaining(deadline), "ffmpeg")
                _check_picture(conformed, total_video_frames, fps, shape, deadline)
                # Chunk files are no longer needed, keeping disk usage bounded
                # to the concatenated picture and the final mux during muxing.
                for path, _ in chunks:
                    path.unlink()
                concat_path.unlink()
                remaining = _remaining(deadline)
                if remaining < 0.6:
                    raise EditorError("Insufficient processing budget for final mux verification", "conform_timeout")
                mux = mux_video(conformed, audio, work / "mux", subtitles_path=subtitles,
                                duration_tolerance_ms=min(1000.0, 1000.0 / fps + 1.0),
                                timeout=remaining / 6)
                final_video = Path(mux["files"]["video"])
                _check_picture(final_video, total_video_frames, fps, shape, deadline)
                _assert_unchanged(inputs)
                _remaining(deadline)
                os.link(final_video, transaction.staging / "video.mp4")
                mux_checks = mux["output"]
                video_hash = mux["video_sha256"]
            input_records = {"video": {"path": str(video), "sha256": inputs[video]},
                             "audio": {"path": str(audio), "sha256": inputs[audio]},
                             "baseline_timeline": {"path": str(baseline_path), "sha256": inputs[baseline_path]},
                             "edited_timeline": {"path": str(edited_path), "sha256": inputs[edited_path]}}
            if subtitles is not None:
                input_records["subtitles"] = {"path": str(subtitles), "sha256": inputs[subtitles]}
            mapping = {
                "schema_version": 1, "status": "ok", "operation": "conform_video",
                "project_sha256": edited["project_sha256"], "inputs": input_records,
                "settings": {"fps": fps, "video_codec": "h264", "crf": 18, "pixel_format": "yuv420p",
                             "frame_quantization": "ceil_cumulative_audio_boundaries",
                             "timeout_seconds": timeout, "max_segments": MAX_SEGMENTS,
                             "max_encoded_picture_bytes": MAX_ENCODED_BYTES},
                "baseline_audio_frames": baseline["total_frames"], "edited_audio_frames": edited["total_frames"],
                "sample_rate": rate, "video_frames": total_video_frames,
                "video_duration_seconds": total_video_frames / fps,
                "audio_duration_seconds": edited["total_frames"] / rate,
                "end_quantization_error_seconds": float(Fraction(total_video_frames, fps)
                                                         - Fraction(edited["total_frames"], rate)),
                "input_video_duration_seconds": video_seconds, "input_video_duration_source": duration_source,
                "input_video_start_seconds": start, "segments": plan,
                "frozen_intervals": [s for s in plan if s["action"] == "hold"],
                "deleted_pauses": deleted_pauses, "warnings": warnings,
                "association": "Caller supplies the video's baseline; durations and timeline identities verified.",
                "visual_review_required": True, "listening_approval": "not_assessed",
                "audio_trimmed_or_padded": False, "mux_checks": mux_checks,
                "video_sha256": video_hash,
            }
            files = {"video": str(transaction.destination / "video.mp4"),
                     "conformance": str(transaction.destination / "conformance.json"),
                     "report": str(transaction.destination / "report.json")}
            report = {"schema_version": 1, "status": "ok", "operation": "conform_video",
                      "project_sha256": edited["project_sha256"], "fps": fps,
                      "video_frames": total_video_frames, "edited_audio_frames": edited["total_frames"],
                      "video_duration_seconds": total_video_frames / fps,
                      "audio_duration_seconds": edited["total_frames"] / rate,
                      "frozen_interval_count": len(mapping["frozen_intervals"]),
                      "deleted_pause_count": len(deleted_pauses), "warnings": warnings,
                      "video_sha256": video_hash, "mux_checks": mux_checks,
                      "inputs": input_records, "files": files}
            _write_json(transaction.staging / "conformance.json", mapping)
            _write_json(transaction.staging / "report.json", report)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, ValueError) as exc:
        raise EditorError(f"Video conformance failed: {exc}", "io_error") from exc
    return report
