"""Fetch the selected official model files only when this script is invoked."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


LOCK = Path(__file__).resolve().parents[1] / "docs" / "models.lock.json"
REPOSITORY = "supertone-oss-archive/supertonic-3"
LICENSE_URL = f"https://huggingface.co/{REPOSITORY}/raw/main/LICENSE"


def verify(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"일반 파일이 아닙니다 — {path.name}")
    if expected is None:
        if b"Open RAIL-M" not in path.read_bytes()[:4096]:
            raise ValueError("모델 라이선스를 확인할 수 없습니다.")
        return
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if path.stat().st_size != expected["size_bytes"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"크기 또는 SHA-256이 다릅니다 — {path.name}. 새 폴더에 받으세요.")


def prepare(root, voice, check_only=False):
    model = json.loads(LOCK.read_text(encoding="utf-8"))["models"][0]
    if model["repository"] != REPOSITORY:
        raise ValueError("공식 모델 저장소를 확인하세요.")
    files = model["files"]
    style = f"voice_styles/{voice}.json"
    selected = {"LICENSE": None, **{k: v for k, v in files.items() if k.startswith("onnx/")},
                style: files[style]}
    root = root.resolve()
    for name, expected in selected.items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"모델 폴더 밖의 파일이나 링크를 사용할 수 없습니다 — {name}")
        if path.exists():
            verify(path, expected)
        elif check_only:
            raise ValueError(f"파일이 없습니다 — {name}")
        else:
            from huggingface_hub import hf_hub_download
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"내려받는 중  {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=root) as temp:
                source = Path(hf_hub_download(repo_id=REPOSITORY, filename=name,
                              revision=model["revision"], local_dir=temp, token=False,
                              endpoint="https://huggingface.co"))
                verify(source, expected)
                os.link(source, path)  # Never replace an existing file.
        print(f"확인 완료  {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=LICENSE_URL)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--voice", choices=["M1", "M2"], default="M1")
    parser.add_argument("--check-only", action="store_true", help="파일 확인만 수행합니다.")
    args = parser.parse_args()
    print(f"Supertonic-3 · BigScience Open RAIL-M\n{LICENSE_URL}\n"
          "모델 사용 조건을 지키고 합성 음성을 공개할 때 AI 생성 사실을 명확히 알리세요.",
          flush=True)
    try:
        prepare(args.model_dir, args.voice, args.check_only)
    except ImportError:
        parser.exit(1, "설치가 필요합니다. python -m pip install -e '.[tts]'\n")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"모델 준비 실패 — {exc}\n")
    except Exception as exc:  # avoid displaying signed download URLs and tokens
        parser.exit(1, f"다운로드 실패 ({type(exc).__name__}). 네트워크와 공식 저장소를 확인하세요.\n")


if __name__ == "__main__":
    main()
