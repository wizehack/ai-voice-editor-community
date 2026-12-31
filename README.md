# AI Voice Editor

**대본 한 줄을 고치면 그 문장만 다시 읽습니다.** 나머지 문장의 녹음은 보존하고, 새 길이에 맞춰 자막 시간을 다시 계산합니다.

한국어 내레이션을 만드는 로컬 편집기입니다. 유료 음성 API 키나 ChatGPT 계정 없이 터미널에서 실행할 수 있습니다. 문장별 WAV, 합친 WAV, SRT 자막과 편집 프로젝트가 남습니다. 내 녹음만 편집하려면 [모델 없이 시작하기](#모델-없이-시작하기)로 이동하세요.

- **권장 환경** · Linux x86-64, Python 3.12, 로컬 디스크. Windows 기본 터미널용 설치 파일·그래픽 편집 화면은 아직 없습니다.
- **설치할 때** · 인터넷이 필요합니다. 음성 합성 모델은 약 399 MB이며 Python 패키지와 작업 파일은 추가 공간을 사용합니다.
- **작업할 때** · 한국어 합성은 CPU에서 실행됩니다. 별도 영상 작업이나 속도·피치 조절에는 FFmpeg와 FFprobe가 필요합니다.
- **공개할 때** · Supertonic-3 합성 음성임을 시청자에게 명확히 알리세요. 예를 들어 영상 초반과 설명란에 “이 영상의 내레이션은 AI로 합성했습니다.”라고 적을 수 있습니다.

## 첫 내레이션 만들기

### 1. 설치

Python 3.12와 venv, Git이 있는 Linux 터미널에서 한 줄씩 실행하세요.

```bash
git clone https://github.com/wizehack/ai-voice-editor-community.git
cd ai-voice-editor-community
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[tts]'
```

GitHub의 **Code → Download ZIP**으로 받았다면 압축을 풀고 그 폴더에서 세 번째 줄부터 시작하세요. 나중에 터미널을 다시 열면 저장소 폴더로 이동해 `source .venv/bin/activate`를 실행합니다.

### 2. 기본 목소리 받기

합성 엔진으로 [Supertonic-3](https://huggingface.co/supertone-oss-archive/supertonic-3)를 사용합니다. 먼저 [모델 라이선스와 부록 A](https://huggingface.co/supertone-oss-archive/supertonic-3/raw/main/LICENSE)를 읽어 보세요. 합성 사실 고지, 동의 없는 사칭 금지, 의료 조언 등 용도 제한이 있습니다. 이 조건을 준수할 경우에만 아래 명령으로 공식 저장소에서 모델과 M1 음성을 받으세요.

```bash
python examples/get_model.py --voice M1 --model-dir models/supertonic-3
```

필요한 파일은 [고정한 모델 버전](docs/models.lock.json)에서 받습니다. 모델 구성과 가중치, 목소리 파일의 SHA-256을 확인합니다. `M2`로 다시 실행하면 공통 파일은 확인만 하고 두 번째 목소리를 추가합니다. 합성 명령 자체는 모델을 내려받지 않습니다.

### 3. 세 문장을 읽어 보기

```bash
cp examples/script.txt script.txt
python examples/narrate.py script.txt --model-dir models/supertonic-3 --voice M1 --output-dir outputs/demo
```

처음 만든 결과는 `outputs/demo/take-001`에 있습니다. **audio.wav**를 재생하고 **subtitles.srt**를 열어 보세요. 첫 합성에는 시간이 걸릴 수 있습니다.

### 4. 두 번째 문장만 바꾸기

복사한 `script.txt`의 두 번째 줄을 바꾸고 UTF-8로 저장합니다. 한 줄에 한 문장씩 적습니다. 아래는 수정한 대본입니다.

```text
오늘은 목소리를 편집해 봅니다.
가운데 문장만 바꿨습니다.
나머지 문장은 그대로 남습니다.
```

**복사 명령은 다시 실행하지 마세요.** 수정한 텍스트가 원래 예제로 바뀝니다. 합성 명령만 다시 실행하세요.

```bash
python examples/narrate.py script.txt --model-dir models/supertonic-3 --voice M1 --output-dir outputs/demo
```

같은 환경에서 대본의 두 번째 줄만 바꾸면 터미널에 **S001 재사용 → S002 새 합성 → S003 재사용**이 표시됩니다. `take-002`에 새 결과가 생기며 첫 번째 결과도 보존됩니다. 마지막 문장의 소리는 같아도 시작 시간은 달라질 수 있습니다.

| 각 take 폴더의 파일 | 용도 |
|---|---|
| `audio.wav`, `subtitles.srt` | 영상 편집기에 불러올 음성과 문장 단위 자막 |
| `clips/S002.wav` | 두 번째 문장만 들어 보는 무손실 파일 |
| `project.json`, `captions.json`, `timeline.json` | 편집 명세, 자막 원문, 실측 시간 정보 |
| `script.txt`, `narration.json` | 읽은 문장과 재사용·파일 해시 기록 |
| `disclosure.txt` | 시청자에게 알릴 문구 예시. 음성이나 영상에 자동 삽입되지는 않습니다. |

**한 문장의 억양만 다시 시도**하려면 합성 명령 뒤에 `--redo 2`를 붙이세요. 모델이 더 자연스럽게 읽는다고 보장할 수 없으므로 두 버전을 직접 비교하세요. 동일한 문장이 반복되면 등장 순서별로 음성을 따로 저장합니다.

**발음과 화면 글자를 따로 쓰려면** 대본에 ‘에이아이’, 자막 파일에는 ‘AI’라고 쓰고 합성 명령에 `--captions captions.txt`를 붙입니다. 빈 줄을 제외한 두 파일의 줄 수가 같아야 합니다. 자막만 고쳐도 기존 음성을 재사용합니다. 문장 사이에 추가하는 쉼은 기본 300밀리초로, `--pause-ms 150`처럼 조절합니다. 전체 합성 속도는 `--speed 1.0`이 기본입니다.

재사용하려면 출력 폴더 안의 `.speech-cache`를 유지하세요. 모델, 목소리, 발음용 문장, 합성 속도, 주요 패키지 버전에 따라 캐시가 달라집니다. 프로젝트를 다른 곳으로 옮길 때는 해당 take 폴더 전체를 복사합니다.

## 모델 없이 시작하기

기존 녹음만 편집할 때는 1단계의 마지막 줄을 `python -m pip install -e .`로 바꿉니다. 모델이나 GPU가 없어도 아래 예제를 실행할 수 있습니다. 이미 설치했다면 바로 진행하세요.

```bash
python examples/make_test_project.py --output-dir demo
voice-editor build demo/project.json --work-dir .cache/editor --captions demo/captions.json --output-dir outputs/test-001
```

시험용 신호만 들어 있는 예제입니다. 내 목소리로 바꾸거나 영상까지 연결하는 방법은 [녹음과 영상 편집](docs/PRODUCTION_WORKFLOW.md)에 있습니다. `voice-editor`의 개별 명령은 기존 결과를 덮어쓰지 않으므로 다시 실행할 때는 새 출력 경로를 지정하세요.

## 더 알아보기

- [기존 영상에 내레이션 반영, 문제 해결, MCP 연결](docs/PRODUCTION_WORKFLOW.md)
- [문장별 속도·음량·구간 교체 형식](docs/PROJECT_FORMAT.md)
- [모델 출처, 사용 제한과 외부 프로그램](THIRD_PARTY_NOTICES.md)
- [MIT 라이선스](LICENSE) · 자체 소스와 문서에 적용됩니다. 외부 음성 모델과 프리셋, 미디어, 실행 파일은 포함하지 않습니다.

이 도구는 AI의 도움을 받아 개발했습니다. 작성한 대본과 입력 음성의 이용 권한을 확인하고, 게시 전에 실제 발음·억양과 화면을 검수해 주세요. 자동 검사는 사람이 듣는 자연스러움까지 판단하지 않습니다.
