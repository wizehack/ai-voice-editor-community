# 외부 구성 요소와 이용 조건

AI Voice Editor의 자체 코드와 문서는 [MIT](LICENSE)로 제공합니다. 별도 설치하는 패키지와 모델, 자신이 입력한 미디어에는 각각의 권리와 조건이 적용됩니다. 이 저장소는 외부 모델·프리셋, 휠, FFmpeg 실행 파일, 원본 음성·영상을 동봉하지 않습니다.

## 음성 합성

- [Supertonic Python 1.3.1](https://pypi.org/project/supertonic/1.3.1/) SDK 코드에는 MIT가 적용됩니다.
- [Supertonic-3 공식 모델](https://huggingface.co/supertone-oss-archive/supertonic-3)과 그 저장소의 [기본 프리셋](https://huggingface.co/supertone-oss-archive/supertonic-3/tree/main/voice_styles) 사용 시 [BigScience Open RAIL-M 원문](https://huggingface.co/supertone-oss-archive/supertonic-3/raw/main/LICENSE)을 따르세요. [모델 버전과 파일 해시](docs/models.lock.json)를 제공합니다. 공식 보관소에서 직접 내려받는 예제는 모델 라이선스를 함께 저장합니다.
- 제5·6조와 부록 A에 따라 합성 사실을 명확히 알리고 용도 제한을 준수해야 합니다. 동의 없는 사칭, 다른 사람에게 해를 끼칠 목적의 허위 정보, 의료 조언 및 의료 결과 해석 등은 금지됩니다. 이 목록은 예시이며 제한 전체는 부록 A를 확인하세요.
- 일반적인 영상 수익화를 일괄 금지하는 조항은 확인되지 않았습니다. 제작자가 결과물 이용에 책임을 지며, 입력 자료의 저작권과 화자 동의, 플랫폼 정책 등은 따로 확인해야 합니다. 개인 목소리나 구매한 스타일에도 사용 권한이 필요합니다.
- 모델을 재배포하거나 웹·API로 원격 제공하는 경우 제1(g)·4·5조를 확인하세요. 이용 제한을 구속력 있는 계약에 반영하고, 이용자에게 조건을 고지하고, 라이선스 사본을 제공하며, 변경 표시와 기존 고지 보존 의무를 지켜야 합니다.
- [공식 프로젝트 보관 공지](https://github.com/supertone-oss-archive/supertonic)에 따르면 기존 라이선스는 유지되며 개발과 지원이 종료되었습니다. 현재의 지원이나 제휴를 의미하지 않습니다. 제7·8조의 버전 및 상표 조건도 확인하세요.
- [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) 라이브러리는 Apache-2.0입니다. 파일을 요청하는 예제를 실행하면 외부 다운로드 서비스와 통신합니다. 합성할 대본을 이 서비스에 전송하지 않습니다.

## 인식과 로컬 도구 연동

| 구성 요소 | 라이선스 및 범위 |
|---|---|
| [faster-whisper 1.2.1](https://pypi.org/project/faster-whisper/1.2.1/) | MIT. 별도로 선택한 ASR 모델의 조건도 확인하세요. [tiny](https://huggingface.co/Systran/faster-whisper-tiny)의 모델 카드 표기는 MIT입니다. |
| [PyAV 16.1.0](https://pypi.org/project/av/16.1.0/) | 소스는 BSD-3-Clause. 바이너리 휠에 포함된 미디어 라이브러리의 조건도 적용될 수 있습니다. |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | MIT. 연결하는 클라이언트의 약관 및 서비스 비용은 별도입니다. |

## 영상과 오디오 변환

[FFmpeg와 FFprobe](https://ffmpeg.org/legal.html)는 사용자가 설치한 프로그램을 별도 프로세스로 호출합니다. [빌드별 라이선스](https://ffmpeg.org/doxygen/trunk/md_LICENSE.html)를 확인하세요. 피치 조절은 [Rubber Band](https://breakfastquay.com/rubberband/license.html), 화면 길이 조절은 libx264를 지원하는 빌드가 필요합니다. 이 라이브러리를 사용하도록 빌드한 FFmpeg에는 GPL이 적용됩니다. `--enable-nonfree` 빌드는 재배포하지 마세요.

이 문서는 소스 저장소의 주요 연동 대상을 안내합니다. 실행 환경·컨테이너·설치 패키지를 재배포하는 경우 실제 포함된 하위 라이브러리, 코덱, 모델별 권리 고지와 필요한 대응 소스 제공 등 추가 조건을 검토하세요.
