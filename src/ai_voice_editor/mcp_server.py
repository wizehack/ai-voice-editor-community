"""Optional local stdio MCP interface, confined to an explicit workspace root."""

from __future__ import annotations

import argparse
from pathlib import Path

from .editing import EditorError


def create_server(root):
    """Build a v1 SDK server; importing the core editor does not require MCP."""
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise EditorError("Install the optional ai-voice-editor[mcp] dependency (mcp>=1.28,<2)",
                          "missing_dependency") from exc
    try:
        workspace = Path(root).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise EditorError(f"Cannot resolve MCP workspace: {exc}", "invalid_path") from exc
    if not workspace.is_dir():
        raise EditorError("MCP workspace must be an existing directory", "invalid_path")

    def resolve(value: str) -> Path:
        if not isinstance(value, str) or not value or "\0" in value:
            raise ToolError("invalid_path: expected a nonempty workspace-relative path")
        try:
            supplied = Path(value).expanduser()
            result = (supplied if supplied.is_absolute() else workspace / supplied).resolve()
            result.relative_to(workspace)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ToolError("invalid_path: path must stay inside the configured workspace") from exc
        return result

    def invoke(function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except EditorError as exc:
            raise ToolError(f"{exc.code}: {exc}") from exc
        except OSError as exc:
            raise ToolError(f"io_error: {exc}") from exc

    server = FastMCP(
        "AI Voice Editor", log_level="WARNING",
        instructions=("Local narration editing. Paths are restricted to the configured workspace. "
                      "Technical success never constitutes listening approval. New output directories "
                      "are required. Review decisions must reflect an explicit reviewer judgement."),
    )
    readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    writing = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=readonly)
    def runtime_status() -> dict:
        """Inspect local editor prerequisites without generating media."""
        from .diagnostics import inspect_runtime
        return invoke(inspect_runtime)

    @server.tool(annotations=readonly)
    def inspect_audio(path: str) -> dict:
        """Inspect a workspace PCM16 WAV and its source hash."""
        from .editing import inspect_audio as implementation
        return invoke(implementation, resolve(path))

    @server.tool(annotations=readonly)
    def validate_project(project: str) -> dict:
        """Validate project inputs and distinguish estimated from measured duration."""
        from .editing import validate_project as implementation
        return invoke(implementation, resolve(project))

    @server.tool(annotations=writing)
    def render_project(project: str, output_dir: str, mode: str = "edited") -> dict:
        """Render narration and exact timing into a new workspace directory."""
        from .editing import render_project as implementation
        return invoke(implementation, resolve(project), resolve(output_dir), mode=mode)

    @server.tool(annotations=writing)
    def compare_sentence(project: str, sentence_id: str, output_dir: str,
                         context: int = 1, gap_ms: int = 500) -> dict:
        """Create before/after audio for an explicitly selected sentence."""
        from .editing import compare_sentence as implementation
        return invoke(implementation, resolve(project), sentence_id, resolve(output_dir),
                      context=context, gap_ms=gap_ms)

    @server.tool(annotations=writing)
    def import_audio(input_path: str, output_dir: str, sample_rate: int = 48000,
                     channels: int = 2, audio_stream: int = 0, timeout: float = 120.0) -> dict:
        """Import a local audio/video stream as PCM16 narration."""
        from .media import import_audio as implementation
        return invoke(implementation, resolve(input_path), resolve(output_dir),
                      sample_rate=sample_rate, channels=channels, audio_stream=audio_stream, timeout=timeout)

    @server.tool(annotations=writing)
    def write_subtitles(timeline: str, captions: str, output_dir: str) -> dict:
        """Create Korean-capable SRT captions from the measured sentence timeline."""
        from .subtitles import write_subtitles as implementation
        return invoke(implementation, resolve(timeline), resolve(captions), resolve(output_dir))

    @server.tool(annotations=writing)
    def retime_subtitles(input_srt: str, baseline_timeline: str,
                         edited_timeline: str, output_dir: str) -> dict:
        """Map existing subtitle times; proportional word timing still needs review."""
        from .subtitles import retime_subtitles as implementation
        return invoke(implementation, resolve(input_srt), resolve(baseline_timeline),
                      resolve(edited_timeline), resolve(output_dir))

    @server.tool(annotations=writing)
    def mux_video(video: str, audio: str, output_dir: str,
                  subtitles: str | None = None, duration_tolerance_ms: float = 100,
                  timeout: float = 120.0) -> dict:
        """Replace video audio when durations agree; never silently truncate narration."""
        from .media import mux_video as implementation
        return invoke(implementation, resolve(video), resolve(audio), resolve(output_dir),
                      subtitles_path=resolve(subtitles) if subtitles is not None else None,
                      duration_tolerance_ms=duration_tolerance_ms, timeout=timeout)

    @server.tool(annotations=writing)
    def run_job(project: str, work_dir: str, mode: str = "edited", force: bool = False) -> dict:
        """Render or reuse an integrity-checked job; force creates a new attempt."""
        from .workflow import run_job as implementation
        return invoke(implementation, resolve(project), resolve(work_dir), mode=mode, force=force)

    @server.tool(annotations=readonly)
    def job_status(work_dir: str, job_id: str | None = None) -> dict:
        """Read technical completion and explicit review state separately."""
        from .workflow import job_status as implementation
        return invoke(implementation, resolve(work_dir), job_id=job_id, allowed_root=workspace)

    @server.tool(annotations=writing)
    def record_review(work_dir: str, job_id: str, decision: str, reviewer: str,
                      note: str = "", expected_audio_sha256: str | None = None) -> dict:
        """Record an explicit person's judgement; approval requires the reviewed audio hash."""
        from .workflow import record_review as implementation
        return invoke(implementation, resolve(work_dir), job_id, decision, reviewer,
                      note=note, expected_audio_sha256=expected_audio_sha256, allowed_root=workspace)

    @server.tool(annotations=writing)
    def shift_pitch(input_path: str, output_dir: str, semitones: float,
                    gain_db: float = 0.0, timeout: float = 120.0) -> dict:
        """Create a replacement asset with explicit pitch adjustment; listening review is required."""
        from .audio_ops import shift_pitch as implementation
        return invoke(implementation, resolve(input_path), resolve(output_dir), semitones,
                      gain_db=gain_db, timeout=timeout)

    @server.tool(annotations=writing)
    def crossfade_audio(left: str, right: str, output_dir: str, overlap_ms: int) -> dict:
        """Explicitly blend two selected boundaries; do not apply automatically to spoken words."""
        from .audio_ops import crossfade_audio as implementation
        return invoke(implementation, resolve(left), resolve(right), resolve(output_dir), overlap_ms)

    @server.tool(annotations=writing)
    def conform_video(video: str, audio: str, baseline_timeline: str, edited_timeline: str,
                      output_dir: str, subtitles: str | None = None, fps: int = 30,
                      timeout: float = 120.0) -> dict:
        """Retime matching baseline picture segments to measured edited narration."""
        from .conformance import conform_video as implementation
        return invoke(implementation, resolve(video), resolve(audio), resolve(baseline_timeline),
                      resolve(edited_timeline), resolve(output_dir),
                      subtitles_path=resolve(subtitles) if subtitles is not None else None,
                      fps=fps, timeout=timeout)

    @server.tool(annotations=writing)
    def build_project(project: str, work_dir: str, output_dir: str,
                      captions: str | None = None, video: str | None = None, fps: int = 30,
                      timeout: float = 120.0) -> dict:
        """Build cached narration, supplied captions and optional synchronized video delivery."""
        from .pipeline import build_project as implementation
        return invoke(implementation, resolve(project), resolve(work_dir), resolve(output_dir),
                      captions_path=resolve(captions) if captions is not None else None,
                      video_path=resolve(video) if video is not None else None, fps=fps, timeout=timeout)

    @server.tool(annotations=readonly)
    def models_status() -> dict:
        """Inspect optional offline speech runtimes; this does not download models."""
        from .speech import models_status as implementation
        return invoke(implementation)

    @server.tool(annotations=writing)
    def transcribe_audio(audio: str, model_dir: str, output_dir: str, language: str = "ko",
                         timeout: float = 120.0) -> dict:
        """Transcribe with an existing local model; transcript matches do not approve pronunciation."""
        from .speech import transcribe_audio as implementation
        return invoke(implementation, resolve(audio), resolve(model_dir), resolve(output_dir),
                      language=language, timeout=timeout)

    @server.tool(annotations=writing)
    def synthesize_speech(text: str, model_dir: str, voice_style: str, output_dir: str,
                          language: str = "ko", speed: float = 1.0, timeout: float = 120.0) -> dict:
        """Generate using an explicitly supplied local model and voice style; no automatic download."""
        from .speech import synthesize_speech as implementation
        return invoke(implementation, resolve(text), resolve(model_dir), resolve(voice_style),
                      resolve(output_dir), language=language, speed=speed, timeout=timeout)

    return server


def serve(root) -> None:
    """Run only stdio; this command does not open a network listener."""
    create_server(root).run(transport="stdio")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="voice-editor-mcp")
    parser.add_argument("--root", required=True, help="Existing directory accessible to this MCP server")
    args = parser.parse_args(argv)
    try:
        serve(args.root)
    except EditorError as exc:
        parser.exit(1, f"{exc.code}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
