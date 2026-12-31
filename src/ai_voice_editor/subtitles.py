"""Measured-timeline SRT generation and conservative subtitle retiming.

This module handles time coordinates and supplied text. It does not recognize
speech or infer phoneme positions. Interior cue boundaries can only be mapped
proportionally; partial cues inside replaced speech are rejected.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import stat

from .editing import EditorError, _OutputDirectory, _path, _sha256, _write_json


MAX_TEXT_BYTES = 16 * 1024 * 1024
MAX_SENTENCES = 10_000
MAX_CUES = 100_000
MAX_CAPTION_CHARACTERS = 20_000
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_TIMECODE = r"([0-9]{2,6}):([0-5][0-9]):([0-5][0-9]),([0-9]{3})"
_RANGE = re.compile(rf"{_TIMECODE}[ \t]+-->[ \t]+{_TIMECODE}\Z")
_TOP_KEYS = {"schema_version", "status", "mode", "audio_format", "total_frames",
             "segments", "source_files", "audio_sha256", "project_sha256"}
_SPEECH_KEYS = {"sentence_id", "kind", "source_role", "source_path", "source_start_frame",
                "source_end_frame", "output_start_frame", "output_end_frame",
                "original_source_path", "original_start_frame", "original_end_frame", "effects"}
_PAUSE_KEYS = {"sentence_id", "kind", "output_start_frame", "output_end_frame"}


def _fail(message: str, code: str = "invalid_subtitles"):
    raise EditorError(message, code)


def _integer(value, label, minimum=0, maximum=None, code="invalid_subtitles"):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        _fail(f"{label} must be an integer in the supported range", code)
    return value


def _object(value, allowed, required, label, code):
    if not isinstance(value, dict) or set(value) - allowed or required - set(value):
        _fail(f"Unsupported or missing fields in {label}", code)
    return value


def _read_bytes(path, label):
    try:
        resolved = _path(path, label).resolve(strict=True)
        if not stat.S_ISREG(resolved.stat().st_mode):
            _fail(f"Expected a regular file for {label}", "invalid_path")
        with resolved.open("rb") as source:
            raw = source.read(MAX_TEXT_BYTES + 1)
        if len(raw) > MAX_TEXT_BYTES:
            _fail(f"{label} exceeds the 16 MiB limit", "input_too_large")
    except EditorError:
        raise
    except (OSError, RuntimeError) as exc:
        raise EditorError(f"Cannot read {label}: {exc}", "io_error") from exc
    return raw, {"path": str(resolved), "sha256": hashlib.sha256(raw).hexdigest()}


def _load_json(path, label, code):
    raw, record = _read_bytes(path, label)

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                _fail(f"Duplicate JSON key in {label}: {key}", code)
            value[key] = item
        return value

    def constant(value):
        _fail(f"Non-finite JSON value in {label}: {value}", code)

    try:
        value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique, parse_constant=constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise EditorError(f"Cannot parse {label}: {exc}", code) from exc
    return value, record


def _format(value, label="audio_format"):
    code = "invalid_timeline"
    _object(value, {"sample_rate", "channels", "sample_width"},
            {"sample_rate", "channels", "sample_width"}, label, code)
    _integer(value["sample_rate"], f"{label}.sample_rate", 8000, 192000, code)
    _integer(value["channels"], f"{label}.channels", 1, 2, code)
    _integer(value["sample_width"], f"{label}.sample_width", 2, 2, code)
    return value


def _digest(value, label):
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        _fail(f"Invalid SHA-256 in {label}", "invalid_timeline")


def _source_name(value):
    if (not isinstance(value, str) or not value or len(value) > 4096
            or any(ord(character) < 32 for character in value)):
        _fail("Invalid source path metadata", "invalid_timeline")


def _validate_timeline(document):
    code = "invalid_timeline"
    _object(document, _TOP_KEYS, _TOP_KEYS, "timeline", code)
    _integer(document["schema_version"], "schema_version", 1, 1, code)
    if document["status"] != "ok" or document["mode"] not in ("baseline", "edited"):
        _fail("Timeline must describe a successful baseline or edited render", code)
    audio_format = _format(document["audio_format"])
    _digest(document["project_sha256"], "project_sha256")
    _digest(document["audio_sha256"], "audio_sha256")
    total = _integer(document["total_frames"], "total_frames", 1, None, code)
    source_files = document["source_files"]
    if not isinstance(source_files, dict) or not 1 <= len(source_files) <= 2 * MAX_SENTENCES:
        _fail("Timeline must include source-file identities", code)
    for name, source in source_files.items():
        _source_name(name)
        _object(source, {"duration_frames", "audio_format", "sha256"},
                {"duration_frames", "audio_format", "sha256"}, "source file", code)
        _integer(source["duration_frames"], "source duration", 1, None, code)
        if _format(source["audio_format"], "source format") != audio_format:
            _fail("Source format differs from timeline format", code)
        _digest(source["sha256"], "source hash")
    segments = document["segments"]
    if not isinstance(segments, list) or not 1 <= len(segments) <= 2 * MAX_SENTENCES:
        _fail("Timeline must contain a supported number of segments", code)
    cursor, seen, preceding = 0, set(), None
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or segment.get("kind") not in ("speech", "pause"):
            _fail(f"Invalid timeline segment {index}", code)
        allowed = _SPEECH_KEYS if segment["kind"] == "speech" else _PAUSE_KEYS
        _object(segment, allowed, allowed - {"effects"}, f"segment {index}", code)
        sentence_id = segment["sentence_id"]
        if not isinstance(sentence_id, str) or _ID.fullmatch(sentence_id) is None:
            _fail("Invalid timeline sentence ID", code)
        start = _integer(segment["output_start_frame"], "output start", 0, None, code)
        end = _integer(segment["output_end_frame"], "output end", 1, total, code)
        if start != cursor or end <= start:
            _fail("Timeline segments must form continuous increasing frame ranges", code)
        cursor = end
        if segment["kind"] == "pause":
            if preceding is None or preceding["kind"] != "speech" or preceding["sentence_id"] != sentence_id:
                _fail("A pause must directly follow its own speech segment", code)
        else:
            if sentence_id in seen:
                _fail("Duplicate speech sentence in timeline", code)
            seen.add(sentence_id)
            if len(seen) > MAX_SENTENCES or segment["source_role"] not in ("original", "replacement"):
                _fail("Invalid speech source role or sentence count", code)
            for prefix, name_key in (("source", "source_path"), ("original", "original_source_path")):
                name = segment[name_key]
                _source_name(name)
                if name not in source_files:
                    _fail("Timeline source metadata is missing", code)
                first = _integer(segment[f"{prefix}_start_frame"], "source start", 0, None, code)
                last = _integer(segment[f"{prefix}_end_frame"], "source end", 1,
                                source_files[name]["duration_frames"], code)
                if last <= first:
                    _fail("Invalid timeline source frame range", code)
            if segment["source_role"] == "original":
                if (segment["source_path"], segment["source_start_frame"], segment["source_end_frame"]) != (
                    segment["original_source_path"], segment["original_start_frame"], segment["original_end_frame"]
                ):
                    _fail("Original speech source identity is inconsistent", code)
            if "effects" in segment:
                effects = segment["effects"]
                if (not isinstance(effects, dict) or not effects or any(
                    not isinstance(key, str) or type(value) not in (int, float)
                    for key, value in effects.items()
                )):
                    _fail("Invalid effect metadata in timeline", code)
                try:
                    if any(not math.isfinite(value) for value in effects.values()):
                        _fail("Non-finite effect metadata in timeline", code)
                except OverflowError as exc:
                    raise EditorError("Effect metadata is outside numeric range", code) from exc
            if document["mode"] == "baseline" and (
                segment["source_role"] != "original" or "effects" in segment
                or end - start != segment["original_end_frame"] - segment["original_start_frame"]
            ):
                _fail("Baseline timeline contains edited speech", code)
        preceding = segment
    if cursor != total:
        _fail("Timeline total does not match its final frame", code)
    return document


def read_timeline(path) -> dict:
    """Read and structurally validate an engine-produced measured timeline."""
    document, _ = _load_json(path, "timeline", "invalid_timeline")
    return _validate_timeline(document)


def _caption_text(value):
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_CAPTION_CHARACTERS:
        _fail("Caption text must be a nonempty string within the supported length")
    value = value.replace("\r\n", "\n")
    if (not value.strip() or value.startswith("\n") or value.endswith("\n")
            or re.search(r"\n[ \t]*\n", value) or "-->" in value
            or any((ord(c) < 32 and c not in "\n\t") or ord(c) == 127 or c in "\x85\u2028\u2029" for c in value)):
        _fail("Caption text contains an empty block, a timecode arrow or unsupported control characters")
    return value


def _frames_to_ms(frames, rate):
    number = Fraction(frames) * 1000 / rate
    return (2 * number.numerator + number.denominator) // (2 * number.denominator)


def _timestamp(milliseconds):
    seconds, fraction = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{fraction:03d}"


def _check_cues(cues):
    if not 1 <= len(cues) <= MAX_CUES:
        _fail("SRT must contain a supported number of cues")
    previous_index, previous_end = 0, 0
    for cue in cues:
        _integer(cue["index"], "cue index", previous_index + 1, 2**31 - 1)
        start = _integer(cue["start_ms"], "cue start")
        end = _integer(cue["end_ms"], "cue end", 1)
        if end <= start or start < previous_end:
            _fail("Subtitle cues must have positive duration and must not overlap")
        cue["text"] = _caption_text(cue["text"])
        previous_index, previous_end = cue["index"], end
    return cues


def _parse_srt(raw):
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeError as exc:
        raise EditorError("SRT must be UTF-8 text", "invalid_subtitles") from exc
    if "\r" in text:
        _fail("Unsupported SRT line endings")
    blocks = re.split(r"\n{2,}", text.strip("\n"))
    if len(blocks) > MAX_CUES:
        _fail("SRT contains too many cues")
    cues = []
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3 or re.fullmatch(r"[0-9]{1,10}", lines[0]) is None:
            _fail("Malformed SRT cue index or empty text")
        match = _RANGE.fullmatch(lines[1])
        if match is None:
            _fail("Malformed SRT time range")
        numbers = list(map(int, match.groups()))
        times = [((numbers[i] * 60 + numbers[i + 1]) * 60 + numbers[i + 2]) * 1000 + numbers[i + 3]
                 for i in (0, 4)]
        cues.append({"index": int(lines[0]), "start_ms": times[0], "end_ms": times[1],
                     "text": "\n".join(lines[2:])})
    return _check_cues(cues)


def read_srt(path) -> list[dict]:
    """Read strict UTF-8 SRT, preserving supplied text and increasing cue IDs."""
    raw, _ = _read_bytes(path, "SRT")
    return _parse_srt(raw)


def _assert_inputs(inputs):
    for name, record in inputs.items():
        if _sha256(Path(record["path"])) != record["sha256"]:
            _fail(f"Input changed during subtitle processing: {name}", "source_changed")


def _publish(cues, output_dir, inputs, operation, timeline, warnings, cue_map):
    _check_cues(cues)
    try:
        with _OutputDirectory(output_dir) as transaction:
            destination = transaction.staging / "subtitles.srt"
            content = "".join(f"{cue['index']}\n{_timestamp(cue['start_ms'])} --> {_timestamp(cue['end_ms'])}\n{cue['text']}\n\n"
                              for cue in cues)
            destination.write_text(content, encoding="utf-8", newline="\n")
            if read_srt(destination) != cues:
                _fail("Subtitle output could not be verified", "output_validation_failed")
            _assert_inputs(inputs)
            result = {
                "schema_version": 1, "status": "ok", "operation": operation,
                "cue_count": len(cues), "subtitles_sha256": _sha256(destination),
                "audio_duration_frames": timeline["total_frames"],
                "audio_duration_ms": _frames_to_ms(timeline["total_frames"], timeline["audio_format"]["sample_rate"]),
                "last_caption_end_ms": cues[-1]["end_ms"],
                "project_sha256": timeline["project_sha256"],
                "timing_method": "sentence_bounds" if operation == "write_subtitles" else "piecewise_proportional",
                "review_required": bool(warnings), "warnings": sorted(warnings),
                "inputs": inputs, "cue_map": cue_map,
                "files": {"subtitles": str(transaction.destination / "subtitles.srt"),
                          "report": str(transaction.destination / "report.json")},
            }
            _write_json(transaction.staging / "report.json", result)
            transaction.publish()
    except EditorError:
        raise
    except (OSError, ValueError) as exc:
        raise EditorError(f"Cannot publish subtitles: {exc}", "io_error") from exc
    return result


def write_subtitles(timeline_path, captions_path, output_dir) -> dict:
    """Generate one supplied caption per measured speech segment, excluding pauses."""
    timeline, timeline_input = _load_json(timeline_path, "timeline", "invalid_timeline")
    _validate_timeline(timeline)
    captions, captions_input = _load_json(captions_path, "captions", "invalid_subtitles")
    _object(captions, {"schema_version", "captions"}, {"schema_version", "captions"}, "captions", "invalid_subtitles")
    _integer(captions["schema_version"], "schema_version", 1, 1)
    entries = captions["captions"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_SENTENCES:
        _fail("captions must contain one entry per sentence")
    supplied = {}
    for entry in entries:
        _object(entry, {"sentence_id", "text"}, {"sentence_id", "text"}, "caption entry", "invalid_subtitles")
        sentence_id = entry["sentence_id"]
        if not isinstance(sentence_id, str) or _ID.fullmatch(sentence_id) is None or sentence_id in supplied:
            _fail("Caption IDs must be valid and unique")
        supplied[sentence_id] = _caption_text(entry["text"])
    speech = [segment for segment in timeline["segments"] if segment["kind"] == "speech"]
    if set(supplied) != {segment["sentence_id"] for segment in speech}:
        _fail("Caption IDs must exactly match timeline speech IDs", "caption_mismatch")
    rate = timeline["audio_format"]["sample_rate"]
    cues, cue_map, warnings = [], [], set()
    for index, segment in enumerate(speech, 1):
        cues.append({"index": index,
                     "start_ms": _frames_to_ms(segment["output_start_frame"], rate),
                     "end_ms": _frames_to_ms(segment["output_end_frame"], rate),
                     "text": supplied[segment["sentence_id"]]})
        cue_map.append({"index": index, "sentence_ids": [segment["sentence_id"]]})
        if segment["source_role"] == "replacement":
            warnings.add("replacement_text_requires_review")
    return _publish(cues, output_dir, {"timeline": timeline_input, "captions": captions_input},
                    "write_subtitles", timeline, warnings, cue_map)


def _associate(baseline, edited):
    if baseline["mode"] != "baseline" or edited["mode"] != "edited":
        _fail("Retiming requires baseline and edited timelines in that order", "timeline_mismatch")
    for key in ("project_sha256", "audio_format", "source_files"):
        if baseline[key] != edited[key]:
            _fail(f"Timeline {key} values do not identify the same render inputs", "timeline_mismatch")
    before = [s for s in baseline["segments"] if s["kind"] == "speech"]
    after = [s for s in edited["segments"] if s["kind"] == "speech"]
    identity = lambda s: (s["sentence_id"], s["original_source_path"], s["original_start_frame"], s["original_end_frame"])
    if [identity(s) for s in before] != [identity(s) for s in after]:
        _fail("Timeline sentence order or original ranges differ", "timeline_mismatch")


def _mapping(baseline, edited):
    rate = baseline["audio_format"]["sample_rate"]
    targets = {(s["sentence_id"], s["kind"]): s for s in edited["segments"]}
    mappings = []
    for segment in baseline["segments"]:
        key = (segment["sentence_id"], segment["kind"])
        target = targets.get(key)
        start_ms = _frames_to_ms(segment["output_start_frame"], rate)
        end_ms = _frames_to_ms(segment["output_end_frame"], rate)
        if segment["kind"] == "speech" and start_ms >= end_ms:
            _fail("A baseline speech segment is shorter than SRT millisecond resolution", "ambiguous_subtitle_timing")
        if target is None:
            anchor = targets[(segment["sentence_id"], "speech")]["output_end_frame"]
            target_start = target_end = anchor
        else:
            target_start, target_end = target["output_start_frame"], target["output_end_frame"]
        mappings.append({"source": segment, "target": target, "start_ms": start_ms, "end_ms": end_ms,
                         "target_start": target_start, "target_end": target_end})
    return mappings


def _map_boundary(milliseconds, mappings, is_start):
    # At an inserted-pause boundary, an end stays with the preceding sentence
    # while a start follows the next sentence past the new pause.
    edge = "start_ms" if is_start else "end_ms"
    candidates = [mapping for mapping in mappings if mapping[edge] == milliseconds]
    if candidates:
        mapping = candidates[-1] if is_start else candidates[0]
        return Fraction(mapping["target_start"] if is_start else mapping["target_end"])
    for mapping in mappings:
        if mapping["start_ms"] < milliseconds < mapping["end_ms"]:
            if mapping["target"] is None:
                _fail("A subtitle boundary lies inside a deleted pause", "ambiguous_subtitle_timing")
            return Fraction(mapping["target_start"]) + Fraction(
                milliseconds - mapping["start_ms"], mapping["end_ms"] - mapping["start_ms"]
            ) * (mapping["target_end"] - mapping["target_start"])
    _fail("Subtitle time lies outside the timeline", "subtitle_out_of_range")


def retime_subtitles(input_srt, baseline_timeline_path, edited_timeline_path, output_dir) -> dict:
    """Move existing cues through measured sentence/pause intervals.

Complete replaced-sentence cues are retained with a review warning. A cue
boundary inside replaced speech is ambiguous and fails. Boundaries inside
changed unreplaced speech use a proportional estimate, never ASR alignment.
"""
    raw, srt_input = _read_bytes(input_srt, "SRT")
    cues = _parse_srt(raw)
    baseline, before_input = _load_json(baseline_timeline_path, "baseline timeline", "invalid_timeline")
    edited, after_input = _load_json(edited_timeline_path, "edited timeline", "invalid_timeline")
    _validate_timeline(baseline)
    _validate_timeline(edited)
    _associate(baseline, edited)
    mappings = _mapping(baseline, edited)
    rate = baseline["audio_format"]["sample_rate"]
    limit = _frames_to_ms(baseline["total_frames"], rate)
    result, cue_map, warnings = [], [], set()
    for cue in cues:
        if cue["end_ms"] > limit:
            _fail("Subtitle cue exceeds the baseline duration", "subtitle_out_of_range")
        sentence_ids = []
        for mapping in mappings:
            if mapping["start_ms"] >= cue["end_ms"] or mapping["end_ms"] <= cue["start_ms"]:
                continue
            source, target = mapping["source"], mapping["target"]
            if source["kind"] != "speech":
                continue
            sentence_ids.append(source["sentence_id"])
            interior = (mapping["start_ms"] < cue["start_ms"] < mapping["end_ms"]
                        or mapping["start_ms"] < cue["end_ms"] < mapping["end_ms"])
            if target["source_role"] == "replacement":
                if interior:
                    _fail("Cannot infer partial subtitle timing inside replacement speech", "ambiguous_subtitle_timing")
                warnings.add("replacement_text_requires_review")
            elif interior and source["output_end_frame"] - source["output_start_frame"] != target["output_end_frame"] - target["output_start_frame"]:
                warnings.add("within_sentence_timing_is_proportional_not_phoneme_aligned")
        if not sentence_ids:
            _fail("A subtitle cue does not intersect a speech segment", "ambiguous_subtitle_timing")
        start = _frames_to_ms(_map_boundary(cue["start_ms"], mappings, True), rate)
        end = _frames_to_ms(_map_boundary(cue["end_ms"], mappings, False), rate)
        result.append({**cue, "start_ms": start, "end_ms": end})
        cue_map.append({"index": cue["index"], "sentence_ids": sentence_ids,
                        "input_start_ms": cue["start_ms"], "input_end_ms": cue["end_ms"],
                        "output_start_ms": start, "output_end_ms": end})
    return _publish(result, output_dir, {"subtitles": srt_input, "baseline_timeline": before_input,
                                        "edited_timeline": after_input},
                    "retime_subtitles", edited, warnings, cue_map)
