"""Private process entry point for optional local neural speech libraries."""

from __future__ import annotations

import contextlib
import json
import numbers
from pathlib import Path
import sys
import wave

from .editing import EditorError, _write_json
from .speech import _number, _transcript_text, _validate_transcript


def _disable_ort_telemetry():
    try:
        import onnxruntime
        onnxruntime.disable_telemetry_events()
    except ImportError:
        pass


def _backend_float(value, label):
    # faster-whisper alignment returns NumPy scalar times/probabilities. Convert
    # real scalars here while retaining strict built-in JSON types in the parent.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise EditorError(f"ASR returned a nonnumeric {label}", "invalid_model_output")
    return _number(float(value), label, -1e100, 1e100, "invalid_model_output")


def _backend_id(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise EditorError("ASR returned a noninteger segment ID", "invalid_model_output")
    return int(value)


def _tts(job, directory):
    import numpy as np
    import supertonic

    _disable_ort_telemetry()
    engine = supertonic.TTS(model="supertonic-3", model_dir=job["model_dir"], auto_download=False,
                            intra_op_num_threads=2, inter_op_num_threads=1)
    style = engine.get_voice_style_from_path(job["voice_style_path"])
    waveform, duration = engine.synthesize(text=Path(job["text_path"]).read_text(encoding="utf-8-sig"),
                                           voice_style=style, lang=job["language"], speed=job["speed"],
                                           total_steps=8, silence_duration=0.3, verbose=False)
    rate = engine.sample_rate
    if type(rate) is not int or not 8000 <= rate <= 192000:
        raise EditorError("TTS returned an unsupported sample rate", "invalid_model_output")
    data = np.asarray(waveform)
    if data.dtype.kind != "f" or data.ndim != 2 or data.shape[0] != 1 or not data.shape[1] or data.shape[1] * 2 > 0xFFFFFFFF - 36:
        raise EditorError("TTS returned an empty or unsupported waveform", "invalid_model_output")
    if not np.isfinite(data).all():
        raise EditorError("TTS returned non-finite audio samples", "invalid_model_output")
    if data.min() < -1.0 or data.max() > 1.0:
        raise EditorError("TTS waveform exceeds normalized PCM bounds", "clipping")
    stated = np.asarray(duration)
    if stated.size != 1 or stated.dtype.kind not in "fi":
        raise EditorError("TTS duration metadata is malformed", "invalid_model_output")
    seconds = _number(float(stated.reshape(-1)[0]), "TTS duration", .000001, 1e9, "invalid_model_output")
    pcm = np.rint(data[0] * 32767.0).astype("<i2").tobytes()
    with wave.open(str(directory / "speech.wav"), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm)
    return {"status": "ok", "backend": "supertonic", "backend_version": getattr(supertonic, "__version__", None),
            "duration_frames": int(data.shape[1]), "model_duration_seconds": seconds}


def _asr(job, directory):
    import faster_whisper

    _disable_ort_telemetry()
    model = faster_whisper.WhisperModel(job["model_dir"], device="cpu", compute_type="int8",
                                       local_files_only=True, cpu_threads=2, num_workers=1)
    generator, info = model.transcribe(job["audio_path"], language=job["language"], task="transcribe",
                                       vad_filter=False, word_timestamps=True, beam_size=5,
                                       condition_on_previous_text=False, log_progress=False)
    segments, candidates = [], []
    for segment in generator:
        if len(segments) >= 100_000:
            raise EditorError("ASR returned too many segments", "invalid_model_output")
        words = [{"start_seconds": _backend_float(word.start, "word start"),
                  "end_seconds": _backend_float(word.end, "word end"),
                  "text": _transcript_text(word.word),
                  "probability": _backend_float(word.probability, "word probability")}
                 for word in (segment.words or [])]
        row = {"id": _backend_id(segment.id), "start_seconds": _backend_float(segment.start, "segment start"),
               "end_seconds": _backend_float(segment.end, "segment end"),
               "text": _transcript_text(segment.text),
               "avg_logprob": _backend_float(segment.avg_logprob, "average log probability"),
               "no_speech_prob": _backend_float(segment.no_speech_prob, "no-speech probability"), "words": words}
        segments.append(row)
        reasons = []
        if row["avg_logprob"] < -1.0:
            reasons.append("low_average_log_probability")
        if row["no_speech_prob"] > 0.6:
            reasons.append("high_no_speech_probability")
        if any(word["probability"] < 0.5 for word in words):
            reasons.append("low_word_probability")
        if reasons:
            candidates.append({"segment_id": row["id"], "reasons": reasons})
    if not segments:
        raise EditorError("ASR returned no speech segments", "empty_transcript")
    document = {"schema_version": 1, "status": "ok", "language": info.language,
                "language_mode": "explicit", "language_detection_performed": False,
                "language_probability": _backend_float(info.language_probability, "language probability"),
                "duration_seconds": job["duration_seconds"],
                "text": "".join(segment["text"] for segment in segments).strip(), "segments": segments,
                "review_candidates": candidates, "review_required": True,
                "candidate_policy": {"avg_logprob_below": -1.0, "no_speech_prob_above": 0.6,
                                     "word_probability_below": 0.5, "calibrated_for_pronunciation": False},
                "pronunciation_approved": False, "timestamp_tolerance_seconds": 0.05}
    _validate_transcript(document, job["duration_seconds"])
    _write_json(directory / "transcript.json", document)
    return {"status": "ok", "backend": "faster_whisper", "backend_version": getattr(faster_whisper, "__version__", None)}


def main():
    try:
        if len(sys.argv) != 2:
            raise EditorError("Speech worker requires one private job file", "invalid_argument")
        path = Path(sys.argv[1]).resolve(strict=True)
        job = json.loads(path.read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(sys.stderr):
            if job.get("operation") == "tts":
                result = _tts(job, path.parent)
            elif job.get("operation") == "asr":
                result = _asr(job, path.parent)
            else:
                raise EditorError("Unknown speech worker operation", "invalid_argument")
    except EditorError as exc:
        result = {"status": "error", "error": {"code": exc.code, "message": str(exc)}}
    except ImportError as exc:
        result = {"status": "error", "error": {"code": "dependency_missing", "message": str(exc)}}
    except Exception as exc:
        result = {"status": "error", "error": {"code": "speech_failed", "message": f"{type(exc).__name__}: {exc}"}}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
