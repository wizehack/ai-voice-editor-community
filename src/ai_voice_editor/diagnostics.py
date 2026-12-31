"""Read-only prerequisite inspection; no media, model or network operations."""

import platform
import re
import shutil
import subprocess
import sys

from . import __version__


REQUIRED_FILTERS = (
    "acrossfade", "adelay", "afade", "apad", "aresample", "asetpts",
    "astats", "atempo", "atrim", "concat", "loudnorm", "silencedetect",
)
OPTIONAL_FILTERS = ("afftdn", "rubberband")
_FILTER_ROW = re.compile(r"^\s*[A-Z.]{3}\s+([A-Za-z0-9_]+)\s+", re.MULTILINE)


def _run(executable: str, arguments: list[str], timeout: float) -> tuple[str, str | None]:
    try:
        result = subprocess.run(
            [executable, *arguments], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after {timeout:g} seconds"
    except OSError as exc:
        return "", f"Could not execute tool: {exc}"
    if result.returncode != 0:
        return "", f"Command exited with status {result.returncode}"
    return result.stdout, None


def inspect_runtime(timeout: float = 10.0) -> dict:
    """Return a versioned diagnostic report for future editing prerequisites.

    ``ok`` describes the local runtime only, not implemented editing features
    or the quality of any narration. All subprocesses have a timeout.
    """
    tools = {}
    errors = []
    warnings = []
    for name in ("ffmpeg", "ffprobe"):
        path = shutil.which(name)
        entry = {"path": path, "available": bool(path), "version": None, "error": None}
        if path is None:
            entry["error"] = f"{name} was not found on PATH"
        else:
            output, error = _run(path, ["-hide_banner", "-version"], timeout)
            first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
            if error:
                entry["error"] = error
            elif not first_line.lower().startswith(f"{name} version "):
                entry["error"] = f"Unexpected {name} version output"
            else:
                entry["version"] = first_line
        if entry["error"]:
            errors.append(f"{name}: {entry['error']}")
        tools[name] = entry

    available = set()
    filter_check = "not_run"
    if tools["ffmpeg"]["path"] and tools["ffmpeg"]["error"] is None:
        output, error = _run(tools["ffmpeg"]["path"], ["-hide_banner", "-filters"], timeout)
        if error:
            filter_check = "failed"
            errors.append(f"ffmpeg filters: {error}")
        else:
            available = set(_FILTER_ROW.findall(output))
            filter_check = "checked"

    missing = [name for name in REQUIRED_FILTERS if name not in available]
    if filter_check == "checked" and missing:
        errors.append("Required FFmpeg filters missing: " + ", ".join(missing))
    optional = {name: name in available for name in OPTIONAL_FILTERS}
    if filter_check == "checked":
        for name, present in optional.items():
            if not present:
                warnings.append(f"Optional FFmpeg filter unavailable: {name}")

    return {
        "schema_version": 1,
        "package_version": __version__,
        "scope": "runtime_prerequisites_only",
        "status": "error" if errors else "ok",
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "platform": platform.platform(),
        "tools": tools,
        "filters": {
            "check": filter_check,
            "required": {name: name in available for name in REQUIRED_FILTERS},
            "missing_required": missing if filter_check == "checked" else None,
            "optional": optional if filter_check == "checked" else None,
        },
        "implemented_commands": [
            "doctor", "inspect", "validate", "render", "compare", "import", "subtitles",
            "retime-srt", "mux", "run", "status", "review", "serve", "pitch", "crossfade",
            "conform", "build", "models-status", "transcribe", "speak",
        ],
        "errors": errors,
        "warnings": warnings,
    }
