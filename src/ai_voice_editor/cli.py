"""Agent-facing commands with JSON results and explicit error exit codes."""

import argparse
import json
import math
import sys

from . import __version__
from .diagnostics import inspect_runtime
from .editing import (
    EditorError, compare_sentence, inspect_audio, render_project, validate_project,
)


def _timeout(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timeout must be a number") from exc
    if not math.isfinite(result) or not 0.1 <= result <= 60.0:
        raise argparse.ArgumentTypeError("timeout must be between 0.1 and 60 seconds")
    return result


def _bounded_int(value: str, minimum: int, maximum: int) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be an integer") from exc
    if not minimum <= result <= maximum:
        raise argparse.ArgumentTypeError(f"value must be between {minimum} and {maximum}")
    return result


def _media_timeout(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timeout must be a number") from exc
    if not math.isfinite(result) or not 0.1 <= result <= 600.0:
        raise argparse.ArgumentTypeError("timeout must be between 0.1 and 600 seconds")
    return result


def _bounded_float(value: str, minimum: float, maximum: float) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a number") from exc
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise argparse.ArgumentTypeError(f"value must be between {minimum} and {maximum}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-editor")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check local FFmpeg/FFprobe prerequisites")
    doctor.add_argument(
        "--timeout", type=_timeout, default=10.0,
        help="Timeout for each local tool invocation in seconds (default: 10)",
    )
    inspect = commands.add_parser("inspect", help="Inspect a PCM16 mono/stereo WAV file")
    inspect.add_argument("path")
    validate = commands.add_parser("validate", help="Validate a sentence-editing project")
    validate.add_argument("project")
    render = commands.add_parser("render", help="Assemble original or edited sentence clips")
    render.add_argument("project")
    render.add_argument("--output-dir", required=True)
    render.add_argument("--mode", choices=("baseline", "edited"), default="edited")
    compare = commands.add_parser("compare", help="Create a contextual before/after comparison")
    compare.add_argument("project")
    compare.add_argument("--sentence", required=True)
    compare.add_argument("--output-dir", required=True)
    compare.add_argument("--context", type=lambda v: _bounded_int(v, 0, 5), default=1)
    compare.add_argument("--gap-ms", type=lambda v: _bounded_int(v, 0, 10000), default=500)
    importer = commands.add_parser("import", help="Decode a local audio/video stream into PCM16 WAV")
    importer.add_argument("input")
    importer.add_argument("--output-dir", required=True)
    importer.add_argument("--sample-rate", type=lambda v: _bounded_int(v, 8000, 192000), default=48000)
    importer.add_argument("--channels", type=lambda v: _bounded_int(v, 1, 2), default=2)
    importer.add_argument("--audio-stream", type=lambda v: _bounded_int(v, 0, 1000), default=0)
    importer.add_argument("--timeout", type=_media_timeout, default=120.0)
    subtitles = commands.add_parser("subtitles", help="Write sentence captions using a measured timeline")
    subtitles.add_argument("timeline")
    subtitles.add_argument("captions")
    subtitles.add_argument("--output-dir", required=True)
    retime = commands.add_parser("retime-srt", help="Retime an existing SRT using original and edited timelines")
    retime.add_argument("input_srt")
    retime.add_argument("--baseline-timeline", required=True)
    retime.add_argument("--edited-timeline", required=True)
    retime.add_argument("--output-dir", required=True)
    mux = commands.add_parser("mux", help="Replace MP4 narration when source durations agree")
    mux.add_argument("video")
    mux.add_argument("audio")
    mux.add_argument("--subtitles")
    mux.add_argument("--output-dir", required=True)
    mux.add_argument("--duration-tolerance-ms", type=lambda v: _bounded_int(v, 0, 1000), default=100)
    mux.add_argument("--timeout", type=_media_timeout, default=120.0)
    run = commands.add_parser("run", help="Render or reuse an integrity-checked repeatable job")
    run.add_argument("project")
    run.add_argument("--work-dir", required=True)
    run.add_argument("--mode", choices=("baseline", "edited"), default="edited")
    run.add_argument("--force", action="store_true")
    status = commands.add_parser("status", help="Read job completion and review status")
    status.add_argument("--work-dir", required=True)
    status.add_argument("--job-id")
    review = commands.add_parser("review", help="Record an explicit review bound to an audio hash")
    review.add_argument("--work-dir", required=True)
    review.add_argument("--job-id", required=True)
    review.add_argument("--decision", choices=("approved", "rejected", "inconclusive"), required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--note", default="")
    review.add_argument("--expected-audio-sha256")
    server = commands.add_parser("serve", help="Serve local MCP tools over stdio inside an explicit workspace")
    server.add_argument("--root", required=True)
    pitch = commands.add_parser("pitch", help="Create an explicit pitch-shifted replacement WAV")
    pitch.add_argument("input")
    pitch.add_argument("--semitones", required=True, type=lambda v: _bounded_float(v, -6, 6))
    pitch.add_argument("--gain-db", type=lambda v: _bounded_float(v, -24, 0), default=0.0)
    pitch.add_argument("--timeout", type=_media_timeout, default=120.0)
    pitch.add_argument("--output-dir", required=True)
    crossfade = commands.add_parser("crossfade", help="Explicitly overlap two WAV boundaries with a linear fade")
    crossfade.add_argument("left")
    crossfade.add_argument("right")
    crossfade.add_argument("--overlap-ms", required=True, type=lambda v: _bounded_int(v, 1, 250))
    crossfade.add_argument("--output-dir", required=True)
    conform = commands.add_parser("conform", help="Retime picture segments to measured edited narration")
    conform.add_argument("video")
    conform.add_argument("audio")
    conform.add_argument("--baseline-timeline", required=True)
    conform.add_argument("--edited-timeline", required=True)
    conform.add_argument("--subtitles")
    conform.add_argument("--fps", type=lambda v: _bounded_int(v, 1, 60), default=30)
    conform.add_argument("--timeout", type=_media_timeout, default=120.0)
    conform.add_argument("--output-dir", required=True)
    build = commands.add_parser("build", help="Build cached narration, captions and optional synchronized MP4")
    build.add_argument("project")
    build.add_argument("--work-dir", required=True)
    build.add_argument("--output-dir", required=True)
    build.add_argument("--captions")
    build.add_argument("--video")
    build.add_argument("--fps", type=lambda v: _bounded_int(v, 1, 60), default=30)
    build.add_argument("--timeout", type=_media_timeout, default=120.0)
    commands.add_parser("models-status", help="Report optional speech dependencies without downloading models")
    transcribe = commands.add_parser("transcribe", help="Transcribe with an explicitly supplied offline Whisper model")
    transcribe.add_argument("input")
    transcribe.add_argument("--model-dir", required=True)
    transcribe.add_argument("--language", default="ko")
    transcribe.add_argument("--timeout", type=_media_timeout, default=120.0)
    transcribe.add_argument("--output-dir", required=True)
    speak = commands.add_parser("speak", help="Synthesize using a supplied local model and explicit voice style")
    speak.add_argument("text")
    speak.add_argument("--model-dir", required=True)
    speak.add_argument("--voice-style", required=True)
    speak.add_argument("--language", default="ko")
    speak.add_argument("--speed", type=lambda v: _bounded_float(v, 0.7, 2.0), default=1.0)
    speak.add_argument("--timeout", type=_media_timeout, default=120.0)
    speak.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "serve":
        from .mcp_server import serve
        try:
            serve(args.root)
        except EditorError as exc:
            print(json.dumps({"status": "error", "error": {"code": exc.code, "message": str(exc)}}),
                  file=sys.stderr)
            return 1
        return 0
    try:
        if args.command == "doctor":
            report = inspect_runtime(timeout=args.timeout)
        elif args.command == "inspect":
            report = inspect_audio(args.path)
        elif args.command == "validate":
            report = validate_project(args.project)
        elif args.command == "render":
            report = render_project(args.project, args.output_dir, mode=args.mode)
        elif args.command == "compare":
            report = compare_sentence(
                args.project, args.sentence, args.output_dir,
                context=args.context, gap_ms=args.gap_ms,
            )
        elif args.command == "import":
            from .media import import_audio
            report = import_audio(args.input, args.output_dir, sample_rate=args.sample_rate,
                                  channels=args.channels, audio_stream=args.audio_stream, timeout=args.timeout)
        elif args.command == "subtitles":
            from .subtitles import write_subtitles
            report = write_subtitles(args.timeline, args.captions, args.output_dir)
        elif args.command == "retime-srt":
            from .subtitles import retime_subtitles
            report = retime_subtitles(args.input_srt, args.baseline_timeline,
                                      args.edited_timeline, args.output_dir)
        elif args.command == "mux":
            from .media import mux_video
            report = mux_video(args.video, args.audio, args.output_dir,
                               subtitles_path=args.subtitles,
                               duration_tolerance_ms=args.duration_tolerance_ms, timeout=args.timeout)
        elif args.command == "run":
            from .workflow import run_job
            report = run_job(args.project, args.work_dir, mode=args.mode, force=args.force)
        elif args.command == "status":
            from .workflow import job_status
            report = job_status(args.work_dir, job_id=args.job_id)
        elif args.command == "review":
            from .workflow import record_review
            report = record_review(args.work_dir, args.job_id, args.decision, args.reviewer,
                                   note=args.note, expected_audio_sha256=args.expected_audio_sha256)
        elif args.command == "pitch":
            from .audio_ops import shift_pitch
            report = shift_pitch(args.input, args.output_dir, args.semitones,
                                 gain_db=args.gain_db, timeout=args.timeout)
        elif args.command == "crossfade":
            from .audio_ops import crossfade_audio
            report = crossfade_audio(args.left, args.right, args.output_dir, args.overlap_ms)
        elif args.command == "conform":
            from .conformance import conform_video
            report = conform_video(args.video, args.audio, args.baseline_timeline, args.edited_timeline,
                                   args.output_dir, subtitles_path=args.subtitles, fps=args.fps, timeout=args.timeout)
        elif args.command == "build":
            from .pipeline import build_project
            report = build_project(args.project, args.work_dir, args.output_dir,
                                   captions_path=args.captions, video_path=args.video, fps=args.fps, timeout=args.timeout)
        elif args.command == "models-status":
            from .speech import models_status
            report = models_status()
        elif args.command == "transcribe":
            from .speech import transcribe_audio
            report = transcribe_audio(args.input, args.model_dir, args.output_dir,
                                      language=args.language, timeout=args.timeout)
        elif args.command == "speak":
            from .speech import synthesize_speech
            report = synthesize_speech(args.text, args.model_dir, args.voice_style, args.output_dir,
                                       language=args.language, speed=args.speed, timeout=args.timeout)
    except EditorError as exc:
        report = {"schema_version": 1, "status": "error", "error": {"code": exc.code, "message": str(exc)}}
    except OSError as exc:
        report = {"schema_version": 1, "status": "error", "error": {"code": "io_error", "message": str(exc)}}
    report["command"] = args.command
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "ok" else 1
