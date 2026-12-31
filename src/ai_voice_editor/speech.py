"""Optional local speech adapters with explicit assets and bounded workers.

The adapters never install dependencies or download model weights. Backend
presence, adapter contract testing and actual neural inference are separate
states. Generated speech and ASR transcripts always require human review.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from .editing import EditorError, _OutputDirectory, _path, _probe, _sha256, _write_json


TTS_MODEL_FILES = (
    "onnx/tts.json", "onnx/unicode_indexer.json", "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx", "onnx/vector_estimator.onnx", "onnx/vocoder.onnx",
)
ASR_MODEL_FILES = ("config.json", "tokenizer.json", "model.bin")
ASR_OPTIONAL_FILES = ("preprocessor_config.json", "vocabulary.json", "vocabulary.txt")
TTS_DEPENDENCIES = ("supertonic", "onnxruntime", "numpy")
ASR_DEPENDENCIES = ("faster_whisper", "ctranslate2", "tokenizers", "av", "numpy", "huggingface_hub")
MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_TEXT_CHARACTERS = 100_000
MAX_TRANSCRIPT_SEGMENTS = 100_000
_LANGUAGE = re.compile(r"[a-z]{2,3}\Z")
TTS_LANGUAGES = frozenset("en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi na".split())
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false", "ORT_DISABLE_TELEMETRY": "1",
    "SUPERTONIC_INTRA_OP_THREADS": "2", "SUPERTONIC_INTER_OP_THREADS": "1",
}


def _number(value, label, minimum, maximum, code="invalid_argument"):
    if type(value) not in (int, float):
        raise EditorError(f"{label} must be a finite number", code)
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise EditorError(f"{label} is outside numeric range", code) from exc
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise EditorError(f"{label} must be from {minimum} through {maximum}", code)
    return value


def _language(value, tts=False):
    if not isinstance(value, str) or _LANGUAGE.fullmatch(value) is None or (tts and value not in TTS_LANGUAGES):
        raise EditorError("An explicit supported lowercase language code is required", "invalid_argument")
    return value


def _regular(path, label, missing_code="io_error"):
    try:
        resolved = _path(path, label).resolve(strict=True)
        if not stat.S_ISREG(resolved.stat().st_mode):
            raise EditorError(f"Expected a regular file for {label}", "invalid_path")
    except EditorError:
        raise
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot resolve {label}: {exc}", missing_code) from exc
    return resolved


def _file_record(path):
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _load_json(path, label, code="invalid_model_assets"):
    path = _regular(path, label, code)
    try:
        with path.open("rb") as source:
            raw = source.read(MAX_JSON_BYTES + 1)
        if not raw or len(raw) > MAX_JSON_BYTES:
            raise EditorError(f"{label} is empty or exceeds the 32 MiB JSON limit", code)

        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise EditorError(f"Duplicate JSON key in {label}", code)
                result[key] = value
            return result

        def invalid(value):
            raise EditorError(f"Non-finite JSON value in {label}: {value}", code)

        def finite_float(value):
            parsed = float(value)
            if not math.isfinite(parsed):
                invalid(value)
            return parsed

        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique,
                          parse_constant=invalid, parse_float=finite_float)
    except EditorError:
        raise
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise EditorError(f"Cannot parse {label}: {exc}", code) from exc


def _module_available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _backend_status(distribution, modules, assets):
    installed = {name: _module_available(name) for name in modules}
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"distribution": distribution, "version": version,
            "modules": installed, "missing_modules": [name for name, present in installed.items() if not present],
            "runtime_modules_present": all(installed.values()), "availability_check": "module_spec_only",
            "model_assets_checked": False, "inference_ready": False,
            "required_model_files": list(assets)}


def models_status() -> dict:
    """Report optional package presence without importing engines or obtaining weights."""
    tts = _backend_status("supertonic", TTS_DEPENDENCIES, TTS_MODEL_FILES)
    tts.update({"model": "supertonic-3", "reference_api_version": "1.3.1",
                "additional_requirements": ["model_dir/voice_styles directory", "explicit voice-style JSON path"],
                "approved_voice_match_verified": False})
    asr = _backend_status("faster-whisper", ASR_DEPENDENCIES, ASR_MODEL_FILES)
    asr.update({"model": "local CTranslate2 Whisper model", "optional_model_files": list(ASR_OPTIONAL_FILES),
                "device": "cpu", "compute_type": "int8"})
    return {"schema_version": 1, "status": "ok", "operation": "models_status",
            "download_policy": "disabled", "inference_executed": False,
            "backends": {"tts": tts, "asr": asr},
            "note": "Package presence does not validate local model files or neural output quality."}


def _require_runtime(modules):
    missing = [name for name in modules if not _module_available(name)]
    if missing:
        raise EditorError("Optional speech runtime modules are missing: " + ", ".join(missing)
                          + ". No installation or download was attempted.", "dependency_missing")


def _model_assets(model_dir, tts=False):
    try:
        root = _path(model_dir, "model directory").resolve(strict=True)
        if not root.is_dir():
            raise EditorError("model_dir must be an existing local directory", "invalid_model_assets")
    except EditorError:
        raise
    except (OSError, RuntimeError) as exc:
        raise EditorError("An existing local model directory is required; downloads are disabled",
                          "model_assets_missing") from exc
    required = TTS_MODEL_FILES if tts else ASR_MODEL_FILES
    missing = [name for name in required if not (root / name).exists()]
    if tts and not (root / "voice_styles").is_dir():
        missing.append("voice_styles/")
    if missing:
        raise EditorError("Missing local model assets: " + ", ".join(missing), "model_assets_missing")
    if tts and not (root / "voice_styles").resolve().is_relative_to(root):
        raise EditorError("The model voice_styles directory must remain inside model_dir", "invalid_model_assets")
    names = list(required)
    if not tts:
        names.extend(name for name in ASR_OPTIONAL_FILES if (root / name).exists())
    else:
        # ONNX external-weight files, if present, are part of the input identity.
        names.extend(path.relative_to(root).as_posix() for path in (root / "onnx").glob("*.data"))
    records = {}
    for name in names:
        path = _regular(root / name, f"model asset {name}", "model_assets_missing")
        if not path.is_relative_to(root):
            raise EditorError("Model asset symlinks must remain inside model_dir", "invalid_model_assets")
        if path.stat().st_size == 0:
            raise EditorError(f"Model asset is empty: {name}", "invalid_model_assets")
        if name.endswith(".json"):
            document = _load_json(path, name)
            if not isinstance(document, (dict, list)) or not document:
                raise EditorError(f"Invalid model JSON container: {name}", "invalid_model_assets")
        records[name] = _file_record(path)
    return root, records


def _voice_style(path):
    path = _regular(path, "voice-style JSON", "model_assets_missing")
    document = _load_json(path, "voice style")
    if not isinstance(document, dict) or not {"style_ttl", "style_dp"} <= set(document):
        raise EditorError("Voice style requires style_ttl and style_dp tensors", "invalid_model_assets")

    def shape_and_count(value, depth=0):
        if depth > 8:
            raise EditorError("Voice tensor nesting is too deep", "invalid_model_assets")
        if isinstance(value, list):
            if not value:
                raise EditorError("Voice tensor data cannot be empty", "invalid_model_assets")
            children = [shape_and_count(item, depth + 1) for item in value]
            if any(child[0] != children[0][0] for child in children):
                raise EditorError("Voice tensor arrays must be rectangular", "invalid_model_assets")
            return (len(value), *children[0][0]), sum(child[1] for child in children)
        _number(value, "voice tensor sample", -1e20, 1e20, "invalid_model_assets")
        return (), 1

    for name in ("style_ttl", "style_dp"):
        tensor = document[name]
        if not isinstance(tensor, dict) or not {"dims", "data"} <= set(tensor):
            raise EditorError("Voice tensor requires dims and data", "invalid_model_assets")
        dimensions = tensor["dims"]
        if (not isinstance(dimensions, list) or not 1 <= len(dimensions) <= 8
                or any(type(value) is not int or not 1 <= value <= 1_000_000 for value in dimensions)):
            raise EditorError("Invalid voice tensor dimensions", "invalid_model_assets")
        expected = math.prod(dimensions)
        if expected > 4_000_000 or shape_and_count(tensor["data"])[1] != expected:
            raise EditorError("Voice tensor dimensions do not match its finite data", "invalid_model_assets")
    return path, _file_record(path)


def _text_file(path):
    path = _regular(path, "speech text")
    try:
        with path.open("rb") as source:
            raw = source.read(MAX_TEXT_BYTES + 1)
        text = raw.decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise EditorError(f"Cannot read UTF-8 speech text: {exc}", "invalid_text") from exc
    if (len(raw) > MAX_TEXT_BYTES or not text.strip() or len(text) > MAX_TEXT_CHARACTERS
            or any(ord(character) < 32 and character not in "\n\r\t" for character in text)):
        raise EditorError("Speech text is empty, too long or contains control characters", "invalid_text")
    return path, _file_record(path)


def _assert_unchanged(inputs, model_assets):
    for record in [*inputs.values(), *model_assets.values()]:
        if _sha256(Path(record["path"])) != record["sha256"]:
            raise EditorError("Speech input or local model changed during processing", "source_changed")


def _worker(job, directory, timeout):
    job_path = directory / "job.json"
    _write_json(job_path, job)
    environment = os.environ.copy()
    environment.update(OFFLINE_ENV)
    command = [sys.executable, "-m", "ai_voice_editor._speech_worker", str(job_path)]
    try:
        with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                    env=environment, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise EditorError(f"Local speech worker exceeded {timeout:g} seconds", "speech_timeout") from exc
    except OSError as exc:
        raise EditorError(f"Cannot start local speech worker: {exc}", "speech_failed") from exc
    try:
        output = directory / "stdout.log"
        if output.stat().st_size > 65536:
            raise EditorError("Speech worker response exceeds its limit", "invalid_model_output")
        document = _load_json(output, "speech worker response", "invalid_model_output")
    except EditorError as exc:
        if result.returncode:
            raise EditorError("Local speech worker failed without a valid response", "speech_failed") from exc
        raise
    if not isinstance(document, dict):
        raise EditorError("Speech worker response must be a JSON object", "invalid_model_output")
    if result.returncode != 0 or document.get("status") != "ok":
        error = document.get("error", {})
        code = error.get("code", "speech_failed") if isinstance(error, dict) else "speech_failed"
        message = str(error.get("message", "Local speech worker failed"))[:2048] if isinstance(error, dict) else "Local speech worker failed"
        if not isinstance(code, str) or not re.fullmatch(r"[a-z_]{1,64}", code):
            code = "speech_failed"
        raise EditorError(message, code)
    expected_backend = "supertonic" if job["operation"] == "tts" else "faster_whisper"
    if document.get("backend") != expected_backend:
        raise EditorError("Speech worker reported an unexpected backend", "invalid_model_output")
    version = document.get("backend_version")
    if version is not None and (not isinstance(version, str) or len(version) > 256):
        raise EditorError("Speech worker version is malformed", "invalid_model_output")
    return document


def _base_report(operation, inputs, assets, model_root, worker):
    return {"schema_version": 1, "status": "ok", "operation": operation,
            "execution": "local_cpu", "download_policy": "disabled",
            "backend": worker["backend"], "backend_version": worker.get("backend_version"),
            "inputs": inputs, "model_directory": str(model_root), "model_assets": assets,
            "review_required": True, "pronunciation_approved": False,
            "approved_voice_match_verified": False}


def synthesize_speech(text_path, model_dir, voice_style_path, output_dir,
                      language="ko", speed=1.0, timeout=120.0) -> dict:
    """Synthesize using explicit local Supertonic-3 weights and voice style."""
    language = _language(language, tts=True)
    speed = _number(speed, "speed", 0.7, 2.0)
    timeout = _number(timeout, "timeout", 0.1, 3600.0)
    text_path, text_input = _text_file(text_path)
    model_root, assets = _model_assets(model_dir, tts=True)
    style_path, style_input = _voice_style(voice_style_path)
    _require_runtime(TTS_DEPENDENCIES)
    inputs = {"text": text_input, "voice_style": style_input}
    try:
        with _OutputDirectory(output_dir) as transaction:
            with tempfile.TemporaryDirectory(prefix=".speech-worker-", dir=str(transaction.staging)) as temporary:
                work = Path(temporary)
                worker = _worker({"operation": "tts", "text_path": str(text_path), "model_dir": str(model_root),
                                  "voice_style_path": str(style_path), "language": language, "speed": speed}, work, timeout)
                speech_path = work / "speech.wav"
                if speech_path.is_symlink():
                    raise EditorError("Worker audio cannot be a symbolic link", "invalid_model_output")
                probe = _probe(speech_path)
                if (probe.frames <= 0 or probe.audio_format["channels"] != 1
                        or type(worker.get("duration_frames")) is not int
                        or worker["duration_frames"] != probe.frames):
                    raise EditorError("Worker audio format or frame count is invalid", "invalid_model_output")
                model_duration = _number(worker.get("model_duration_seconds"), "TTS model duration",
                                         .000001, 1e9, "invalid_model_output")
                _assert_unchanged(inputs, assets)
                shutil.move(str(speech_path), transaction.staging / "speech.wav")
            result = {**_base_report("synthesize_speech", inputs, assets, model_root, worker),
                      "model": "supertonic-3", "language": language, "speed": speed,
                      "audio_format": probe.audio_format, "duration_frames": probe.frames,
                      "duration_seconds": probe.frames / probe.audio_format["sample_rate"],
                      "model_duration_seconds": model_duration,
                      "audio_sha256": probe.sha256,
                      "files": {"audio": str(transaction.destination / "speech.wav"),
                                "report": str(transaction.destination / "report.json")}}
            _write_json(transaction.staging / "report.json", result)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EditorError(f"Speech synthesis failed: {exc}", "speech_failed") from exc
    return result


def _transcript_text(value):
    if (not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_CHARACTERS
            or any(ord(character) < 32 and character not in "\n\r\t" for character in value)):
        raise EditorError("Model returned empty or malformed transcript text", "invalid_model_output")
    return value


def _validate_transcript(document, duration):
    if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
            or document["schema_version"] != 1 or document.get("status") != "ok"):
        raise EditorError("Invalid transcript document", "invalid_model_output")
    _transcript_text(document.get("text"))
    language = document.get("language")
    if not isinstance(language, str) or _LANGUAGE.fullmatch(language) is None:
        raise EditorError("Invalid model language code", "invalid_model_output")
    if document.get("review_required") is not True or document.get("pronunciation_approved") is not False:
        raise EditorError("Transcripts must retain human-review requirements", "invalid_model_output")
    _number(document.get("language_probability"), "language probability", 0, 1, "invalid_model_output")
    actual_duration = _number(document.get("duration_seconds"), "input duration", 0.000001, 1e9, "invalid_model_output")
    if abs(actual_duration - duration) > 1e-6:
        raise EditorError("Transcript duration differs from its source", "invalid_model_output")
    segments = document.get("segments")
    if not isinstance(segments, list) or not 1 <= len(segments) <= MAX_TRANSCRIPT_SEGMENTS:
        raise EditorError("Model did not return a nonempty transcript", "empty_transcript")
    previous_id, previous_end, word_count = -1, 0.0, 0
    for segment in segments:
        if not isinstance(segment, dict) or type(segment.get("id")) is not int or segment["id"] <= previous_id:
            raise EditorError("Transcript segment IDs must increase", "invalid_model_output")
        start = _number(segment.get("start_seconds"), "segment start", 0, duration + .05, "invalid_model_output")
        end = _number(segment.get("end_seconds"), "segment end", 0, duration + .05, "invalid_model_output")
        if end <= start or start < previous_end:
            raise EditorError("Transcript segments must have positive nonoverlapping times", "invalid_model_output")
        _transcript_text(segment.get("text"))
        _number(segment.get("avg_logprob"), "average log probability", -1e6, 0, "invalid_model_output")
        _number(segment.get("no_speech_prob"), "no-speech probability", 0, 1, "invalid_model_output")
        words = segment.get("words")
        if not isinstance(words, list):
            raise EditorError("Invalid transcript word list", "invalid_model_output")
        last_word_end = start
        for word in words:
            if not isinstance(word, dict):
                raise EditorError("Invalid transcript word", "invalid_model_output")
            word_start = _number(word.get("start_seconds"), "word start", start, end, "invalid_model_output")
            word_end = _number(word.get("end_seconds"), "word end", start, end, "invalid_model_output")
            if word_end < word_start or word_start < last_word_end:
                raise EditorError("Transcript word times are invalid", "invalid_model_output")
            _transcript_text(word.get("text"))
            _number(word.get("probability"), "word probability", 0, 1, "invalid_model_output")
            last_word_end = word_end
            word_count += 1
        previous_id, previous_end = segment["id"], end
    if word_count > 1_000_000:
        raise EditorError("Transcript contains too many words", "invalid_model_output")
    if "".join(segment["text"] for segment in segments).strip() != document["text"]:
        raise EditorError("Transcript text differs from its segments", "invalid_model_output")
    candidates = document.get("review_candidates")
    if not isinstance(candidates, list) or len(candidates) > len(segments):
        raise EditorError("Invalid transcript review candidates", "invalid_model_output")
    segment_ids = {segment["id"] for segment in segments}
    candidate_ids = set()
    allowed_reasons = {"low_average_log_probability", "high_no_speech_probability", "low_word_probability"}
    for candidate in candidates:
        if (not isinstance(candidate, dict) or type(candidate.get("segment_id")) is not int
                or candidate["segment_id"] not in segment_ids or candidate["segment_id"] in candidate_ids
                or not isinstance(candidate.get("reasons"), list) or not candidate["reasons"]
                or any(not isinstance(reason, str) or reason not in allowed_reasons for reason in candidate["reasons"])):
            raise EditorError("Invalid transcript review candidate", "invalid_model_output")
        candidate_ids.add(candidate["segment_id"])
    return document


def transcribe_audio(audio_path, model_dir, output_dir, language="ko", timeout=120.0) -> dict:
    """Transcribe a PCM16 WAV using an explicitly local CPU/int8 Whisper model."""
    language = _language(language)
    timeout = _number(timeout, "timeout", 0.1, 3600.0)
    audio_path = _regular(audio_path, "ASR input audio")
    audio = _probe(audio_path)
    if not audio.frames:
        raise EditorError("ASR input audio is empty", "invalid_audio")
    model_root, assets = _model_assets(model_dir)
    _require_runtime(ASR_DEPENDENCIES)
    inputs = {"audio": _file_record(audio_path)}
    duration = audio.frames / audio.audio_format["sample_rate"]
    try:
        with _OutputDirectory(output_dir) as transaction:
            with tempfile.TemporaryDirectory(prefix=".speech-worker-", dir=str(transaction.staging)) as temporary:
                work = Path(temporary)
                worker = _worker({"operation": "asr", "audio_path": str(audio_path), "model_dir": str(model_root),
                                  "language": language, "duration_seconds": duration}, work, timeout)
                transcript_path = work / "transcript.json"
                if transcript_path.is_symlink():
                    raise EditorError("Worker transcript cannot be a symbolic link", "invalid_model_output")
                transcript = _validate_transcript(_load_json(transcript_path, "transcript", "invalid_model_output"), duration)
                _assert_unchanged(inputs, assets)
                transcript_hash = _sha256(transcript_path)
                shutil.move(str(transcript_path), transaction.staging / "transcript.json")
            result = {**_base_report("transcribe_audio", inputs, assets, model_root, worker),
                      "requested_language": language, "language": transcript["language"],
                      "language_mode": "explicit", "language_detection_performed": False,
                      "language_probability": transcript["language_probability"], "duration_seconds": duration,
                      "segment_count": len(transcript["segments"]), "transcript_sha256": transcript_hash,
                      "candidate_count": len(transcript["review_candidates"]),
                      "files": {"transcript": str(transaction.destination / "transcript.json"),
                                "report": str(transaction.destination / "report.json")}}
            _write_json(transaction.staging / "report.json", result)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EditorError(f"Speech transcription failed: {exc}", "speech_failed") from exc
    return result
