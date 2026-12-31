# 녹음과 영상 편집

[처음 설치하기](../README.md) · [편집 프로젝트 명세](PROJECT_FORMAT.md) · [외부 도구와 모델](../THIRD_PARTY_NOTICES.md)

## 내 목소리로 한 문장 고치기

1. 기존 내레이션과 다시 녹음한 부분을 준비합니다. 배경음과 내레이션이 합쳐진 영상은 먼저 별도의 음성 트랙을 확보하세요. 이 도구에는 음원 분리 모델이 없습니다.
2. MP3·MP4·AAC라면 로컬 FFmpeg와 FFprobe를 설치하고 다음처럼 같은 형식의 WAV로 가져옵니다. 이미 동일 규격의 PCM16 WAV라면 변환을 건너뛰어도 됩니다.
3. 프로젝트 폴더 안에 음성 파일을 두고, 바꿀 구간의 시작 프레임과 끝 프레임을 지정합니다. 48 kHz에서는 1초가 48,000프레임입니다. 끝 프레임은 포함하지 않습니다.

```bash
voice-editor doctor
voice-editor import original.mp4 --sample-rate 48000 --channels 1 --output-dir workspace/original
voice-editor import new.mp3 --sample-rate 48000 --channels 1 --output-dir workspace/line
voice-editor inspect workspace/original/audio.wav
voice-editor inspect workspace/line/audio.wav
```

[프로젝트 명세의 예](PROJECT_FORMAT.md)를 참고해 `workspace/project.json`을 작성합니다. 위 예제에서 음성 파일 상대 경로는 `original/audio.wav`와 `line/audio.wav`입니다. 실제 파일 길이에 맞춰 원본과 교체 구간을 정하세요. 대본이 없어도 편집할 수 있습니다. 아래에서는 두 번째 문장의 ID가 `S002`라고 가정합니다.

```bash
voice-editor validate workspace/project.json
voice-editor compare workspace/project.json --sentence S002 --context 1 --output-dir outputs/compare-01
voice-editor render workspace/project.json --output-dir outputs/voice-01
```

`compare-01/ab.wav`에서 앞뒤 문장과 함께 원본, 짧은 무음, 수정본을 들을 수 있습니다. 원본이 잘린 경우에는 정상 발음을 다시 녹음하거나 생성한 뒤 `edit.replacement`로 지정하세요.

## 자막과 MP4까지 확인하는 예제

다음은 실제 음성·촬영 영상 없이 수행하는 단독 예제입니다. FFmpeg, FFprobe와 libx264 인코더를 사용할 수 있는 Linux 터미널이 필요합니다. 검은 화면과 시험 신호를 사용합니다.

```bash
python examples/make_test_project.py --output-dir workspace/test
ffmpeg -n -f lavfi -i 'color=c=black:s=640x360:r=30:duration=3.1' -c:v libx264 -pix_fmt yuv420p workspace/test/base.mp4
voice-editor build workspace/test/project.json --work-dir .cache/editor --captions workspace/test/captions.json --video workspace/test/base.mp4 --fps 30 --output-dir outputs/video-01
```

`outputs/video-01/video.mp4`에서 자막 트랙을 켜 보세요. 예제의 원본은 3.100초이며 두 번째 구간을 바꾼 뒤의 음성은 2.950초입니다. 30fps로 화면을 맞추면 프레임 단위로 반올림되어 약간의 차이가 생깁니다. 실제 작업의 입력 비디오는 편집 전 프로젝트의 원본 음성과 장면 순서·길이가 맞아야 합니다.

- `captions.json`에는 프로젝트 문장 ID와 대응하는 자막을 한 문장씩 지정합니다. `examples/narrate.py`를 실행했다면 각 take에 이 파일이 있습니다.
- `build`는 한 프로젝트 안의 원본 구간과 `edit`의 변경 내용을 비교합니다. 대본을 재합성해 만든 개별 take 두 개가 자동으로 서로 연결되지는 않습니다. 이미 만들어 둔 영상의 시간을 바꾸려면 원래 take의 **복사본**에 새 WAV를 넣고 해당 문장의 `edit.replacement`에 지정하세요.
- 원본 영상에 있던 음성·배경음·선택 자막은 새 트랙으로 대체됩니다. 화면에 인쇄된 자막은 제거되지 않습니다. 입력 자료는 보존하고 새 폴더에 출력합니다.
- 화면과 시간이 일치하는 경우 `voice-editor mux original.mp4 narration.wav --subtitles captions.srt --output-dir outputs/mux-01`로 합칠 수 있습니다.

## 자주 만나는 문제

| 증상 | 확인할 내용 |
|---|---|
| `No module named ai_voice_editor` | 저장소 안에서 `source .venv/bin/activate`를 실행하고 `python -m pip install -e '.[tts]'`로 설치하세요. |
| 음성 패키지 또는 모델 누락 | `voice-editor models-status`는 패키지 존재 여부를 확인합니다. 기본 모델 파일은 `python examples/get_model.py --voice M1 --model-dir models/supertonic-3 --check-only`로 따로 검사하세요. |
| 모델 다운로드가 중단됨 | 같은 명령을 다시 실행하면 이미 검증한 파일은 건너뜁니다. 크기나 해시가 다른 파일은 새 폴더에 받으세요. |
| 다운로드를 직접 하고 싶음 | [고정 리비전](https://huggingface.co/supertone-oss-archive/supertonic-3/tree/aafc6e32416a594460b32413efc49d7fe4ce6d46)의 LICENSE, onnx 폴더의 여섯 파일과 원하는 voice_styles JSON을 폴더 구조 그대로 받으세요. 기본 다운로드 도우미는 M1과 M2만 지원합니다. |
| 음성은 만들었는데 자막이 너무 길게 표시됨 | 읽기 좋은 문장 단위로 줄을 나누세요. `--captions`는 표시할 문구를 따로 지정합니다. 음성에서 단어 경계를 자동 검출하지 않습니다. |
| `output_exists` | 개별 CLI 명령에는 새 결과 경로가 필요합니다. `examples/narrate.py`는 같은 출력 폴더에 다음 번호의 take를 만듭니다. |
| `clipping` | 음량 증가 값을 줄이세요. 모델의 합성에서 문제가 발생한 경우에는 문장을 짧게 나눠 다시 실행해 보세요. |
| `flock` 또는 하드 링크 오류 | Linux에서 잠금과 하드 링크를 지원하는 로컬 디스크를 사용하세요. |
| 속도 조절·피치·영상 처리 오류 | `voice-editor doctor`와 `ffmpeg -encoders`를 확인하세요. 피치는 rubberband 필터, 화면 재인코딩은 libx264가 필요합니다. |

## 선택 기능

- **한국어 전사** · `python -m pip install -e '.[asr]'`로 설치합니다. 사용 권한이 있는 [CTranslate2 Whisper 모델](https://huggingface.co/Systran/faster-whisper-tiny)을 따로 준비한 후 `voice-editor transcribe audio.wav --model-dir models/faster-whisper-tiny --language ko --output-dir outputs/asr-01`로 실행하세요. 단어 시각과 검토 후보가 생성됩니다. 인식이 정확해도 자연스러운 억양을 보장하지 않습니다.
- **MCP** · `python -m pip install -e '.[mcp]'`로 설치하고 로컬 MCP 클라이언트에서 가상환경의 `voice-editor-mcp` 실행 파일에 `--root`와 기존 프로젝트 전용 폴더의 절대 경로를 전달하세요. 표준 입출력 방식입니다. 대본·작업 데이터가 클라이언트나 연결된 서비스로 전송되는지 먼저 점검하세요. 민감한 파일이 들어 있는 홈 폴더 전체를 열지 마세요.
- **테스트** · 개발 환경에서는 저장소 루트에서 `PYTHONPATH=src python -m unittest discover -s tests -v`를 실행합니다. 일부 테스트는 FFmpeg 등 선택 구성 요소가 없으면 건너뜁니다. 합성·인식의 자동 테스트에는 모의 엔진을 사용합니다.

생성 결과를 공개할 때 [사용 조건과 AI 합성 고지](../THIRD_PARTY_NOTICES.md)를 다시 확인하세요. 문제를 신고할 때는 원본 대본, 실제 녹음, 모델, 토큰과 로컬 사용자 경로를 제외하고 재현 가능한 최소 예제와 오류 문구만 올려 주세요.
