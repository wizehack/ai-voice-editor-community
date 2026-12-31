"""Build a take from a Korean script, keeping all earlier takes intact."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tempfile

from ai_voice_editor import __version__
from ai_voice_editor.editing import EditorError, inspect_audio, render_project
from ai_voice_editor.speech import _model_assets, _voice_style, synthesize_speech
from ai_voice_editor.subtitles import write_subtitles

NOTICE = "이 내레이션은 AI로 합성했습니다."
LICENSE = "https://huggingface.co/supertone-oss-archive/supertonic-3/raw/main/LICENSE"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def lines(path):
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("대본과 자막은 각각 1 MiB 이내의 UTF-8 텍스트 파일로 지정하세요.")
    rows = [row.strip() for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
    if not 1 <= len(rows) <= 5000 or any(len(row) > 500 or "-->" in row for row in rows):
        raise ValueError("한 줄에 500자 이내, 최대 5,000문장까지 입력하세요. --> 표시는 빼 주세요.")
    return rows


@contextmanager
def lock(root):
    try:
        import fcntl
    except ImportError:
        raise ValueError("이 예제는 Linux에서 실행하세요.") from None
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".narrate.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("같은 출력 폴더에서 다른 합성이 진행 중입니다.") from None
        yield


def model_identity(root, style, speed):
    _, files = _model_assets(root, tts=True)
    _, preset = _voice_style(style)
    return {"schema": 1, "editor": __version__, "language": "ko", "speed": speed,
            "versions": {k: importlib.metadata.version(k)
                         for k in ("supertonic", "onnxruntime", "numpy")},
            "voice": preset["sha256"],
            "model": {key: value["sha256"] for key, value in files.items()}}


def cached_wav(cache, text, identity, regenerate, work, model, style, occurrence):
    # Hash the text separately so the cache can validate the speech worker report.
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    key = hashlib.sha256(json.dumps([identity, digest], sort_keys=True).encode()).hexdigest()
    # Identical dialogue on different lines can be redone independently.
    if occurrence > 1:
        key += f"-{occurrence}"
    folder = cache / key
    if folder.is_symlink():
        raise ValueError("캐시 경로에 심볼릭 링크를 사용할 수 없습니다.")
    folder.mkdir(exist_ok=True)
    previous = sorted(folder.glob("v[0-9]*"), reverse=True)
    if not regenerate and previous:
        entry = previous[0]
        report = entry / "report.json"
        audio = entry / "speech.wav"
        if not any(p.is_symlink() for p in (entry, report, audio)):
            try:
                data = json.loads(report.read_text(encoding="utf-8"))
                if (data["inputs"]["text"]["sha256"] == digest
                        and data["inputs"]["voice_style"]["sha256"] == identity["voice"]
                        and data["speed"] == identity["speed"]
                        and data["language"] == identity["language"]
                        and {k: v["sha256"] for k, v in data["model_assets"].items()} == identity["model"]
                        and inspect_audio(audio)["sha256"] == data["audio_sha256"]):
                    return audio, True
            except (EditorError, OSError, KeyError, TypeError, AttributeError, ValueError):
                pass  # Keep damaged files but never reuse them.

    version = max((int(p.name[1:]) for p in previous if p.name[1:].isdigit()), default=0) + 1
    target = folder / f"v{version:08}"
    source = work / "line.txt"
    source.write_text(text, encoding="utf-8")
    data = synthesize_speech(source, model, style, target, language="ko", speed=identity["speed"])
    if (data["inputs"]["text"]["sha256"] != digest
            or data["inputs"]["voice_style"]["sha256"] != identity["voice"]
            or {k: v["sha256"] for k, v in data["model_assets"].items()} != identity["model"]):
        raise ValueError("작업 중 입력 또는 모델이 변경되었습니다. 다시 실행하세요.")
    return target / "speech.wav", False


def narrate(args):
    script = lines(args.script)
    captions = lines(args.captions) if args.captions else script
    if len(captions) != len(script):
        raise ValueError("대본과 자막의 빈 줄을 제외한 줄 수가 다릅니다.")
    if args.redo and not 1 <= args.redo <= len(script):
        raise ValueError("다시 읽을 문장 번호를 확인하세요.")
    root = args.output_dir.resolve()
    model = args.model_dir.resolve()
    style = model / "voice_styles" / f"{args.voice}.json"
    identity = model_identity(model, style, args.speed)
    entries, texts, log = [], [], []
    with lock(root), tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        cache = root / ".speech-cache"
        if cache.is_symlink():
            raise ValueError("캐시 경로에 심볼릭 링크를 사용할 수 없습니다.")
        cache.mkdir(exist_ok=True)
        number = max((int(p.name[5:]) for p in root.glob("take-*") if p.name[5:].isdigit()),
                     default=0) + 1
        take = root / f"take-{number:03}"
        if take.is_symlink() or take.exists():
            raise ValueError("출력 경로가 이미 있습니다.")
        staging = work / "output"
        clips = staging / "clips"
        clips.mkdir(parents=True)
        counts = Counter()
        for i, (text, caption) in enumerate(zip(script, captions), 1):
            counts[text] += 1
            sid = f"S{i:03}"
            audio, reused = cached_wav(cache, text, identity, args.redo == i, work, model, style, counts[text])
            path = clips / f"{sid}.wav"
            shutil.copyfile(audio, path)
            info = inspect_audio(path)
            fmt = info["audio_format"]
            frames = round(fmt["sample_rate"] * args.pause_ms / 1000) if i < len(script) else 0
            entries.append({"id": sid, "source": {"path": f"clips/{sid}.wav", "start_frame": 0,
                             "end_frame": info["duration_frames"]}, "pause_after_frames": frames})
            texts.append({"sentence_id": sid, "text": caption})
            log.append({"sentence_id": sid, "reused": reused, "sha256": info["sha256"]})
            print(f"{sid}  {'재사용' if reused else '새 합성'}  {info['duration_seconds']:.2f}초", flush=True)

        save(staging / "project.json", {"schema_version": 1, "audio_format": fmt, "sentences": entries})
        save(staging / "captions.json", {"schema_version": 1, "captions": texts})
        (staging / "script.txt").write_text("\n".join(script) + "\n", encoding="utf-8")
        (staging / "disclosure.txt").write_text(NOTICE + "\n", encoding="utf-8")
        rendered = render_project(staging / "project.json", work / "render")
        write_subtitles(work / "render/timeline.json", staging / "captions.json", work / "subs")
        for name in ("audio.wav", "timeline.json"):
            shutil.copyfile(work / "render" / name, staging / name)
        shutil.copyfile(work / "subs/subtitles.srt", staging / "subtitles.srt")
        save(staging / "narration.json", {"ai_generated": True, "disclosure": NOTICE,
             "model_license": LICENSE, "voice": args.voice, "identity": identity,
             "audio_sha256": rendered["audio_sha256"], "sentences": log, "review_required": True})
        staging.rename(take)
    return take


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--voice", default="M1", choices=[f"{p}{i}" for p in "MF" for i in range(1, 6)])
    parser.add_argument("--speed", type=float, default=1.0, help="합성 속도 0.7~2.0")
    parser.add_argument("--pause-ms", type=int, default=300, help="문장 사이의 추가 쉼 0~5000 ms")
    parser.add_argument("--captions", type=Path, help="화면 표시용 문장 파일")
    parser.add_argument("--redo", type=int, help="같은 대본으로 다시 읽을 문장 번호, 1부터 시작")
    args = parser.parse_args()
    if not 0.7 <= args.speed <= 2 or not 0 <= args.pause_ms <= 5000 or args.redo == 0:
        parser.error("속도, 추가 쉼 또는 다시 읽을 문장 번호를 확인하세요.")
    print(f"AI 음성 생성 · Supertonic-3\n모델 이용 조건  {LICENSE}\n"
          f"발표할 때 합성 사실을 명확히 알리세요. 예시 문구  {NOTICE}", flush=True)
    try:
        result = narrate(args)
    except importlib.metadata.PackageNotFoundError:
        parser.exit(1, "음성 패키지를 설치하세요. python -m pip install -e '.[tts]'\n")
    except (EditorError, OSError, ValueError) as exc:
        parser.exit(1, f"처리 실패 — {exc}\n")
    print(f"저장 완료  {result}\naudio.wav와 subtitles.srt를 함께 확인하세요.")


if __name__ == "__main__":
    main()
