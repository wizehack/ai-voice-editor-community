"""Create non-speech, non-musical PCM fixtures for technical testing only."""

import argparse
from array import array
import json
from pathlib import Path
import random
import sys
import wave


def write_noise(path: Path, frames: int, seed: int) -> None:
    randomizer = random.Random(seed)
    values = array("h", (randomizer.randint(-1200, 1200) for _ in range(frames)))
    if sys.byteorder != "little":
        values.byteswap()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(values.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() or output.is_symlink():
        parser.error("output directory must not already exist")
    output.mkdir(parents=True)
    audio = output / "audio"
    audio.mkdir()
    write_noise(audio / "original.wav", 144000, 31)
    write_noise(audio / "replacement.wav", 36000, 73)
    project = {
        "schema_version": 1,
        "audio_format": {"sample_rate": 48000, "channels": 1, "sample_width": 2},
        "sentences": [
            {
                "id": "S001",
                "source": {"path": "audio/original.wav", "start_frame": 0, "end_frame": 48000},
                "pause_after_frames": 2400,
            },
            {
                "id": "S002",
                "source": {"path": "audio/original.wav", "start_frame": 48000, "end_frame": 96000},
                "pause_after_frames": 2400,
                "edit": {
                    "replacement": {"path": "audio/replacement.wav", "start_frame": 0, "end_frame": 36000},
                    "pause_after_frames": 7200,
                },
            },
            {
                "id": "S003",
                "source": {"path": "audio/original.wav", "start_frame": 96000, "end_frame": 144000},
            },
        ],
    }
    target = output / "project.json"
    target.write_text(json.dumps(project, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    captions = {"schema_version": 1, "captions": [
        {"sentence_id": item["id"], "text": f"{item['id']} 기술 검사 신호 — 실제 발화가 아닙니다."}
        for item in project["sentences"]
    ]}
    (output / "captions.json").write_text(
        json.dumps(captions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "project": str(target.resolve()),
                      "content": "synthetic non-speech noise; not for listening-quality evaluation"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
