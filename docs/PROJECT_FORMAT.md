# 편집 프로젝트 명세 — schema_version 1

문장 단위 편집 프로젝트의 첫 번째 형식을 설명한다. 입력은 동일한 형식의 PCM 16-bit WAV(모노 또는 스테레오)이며 구간 교체·쉼·속도·음량 조절을 지원한다. 효과가 없는 구간은 Python 표준 라이브러리로 복사해 PCM을 보존한다. 일반 형식 변환은 `import`, 자막·영상 출력은 별도 명령과 `build`에서 수행한다.

## JSON 예

```json
{
  "schema_version": 1,
  "audio_format": {"sample_rate": 48000, "channels": 1, "sample_width": 2},
  "sentences": [
    {
      "id": "S001",
      "source": {"path": "audio/original.wav", "start_frame": 0, "end_frame": 48000},
      "pause_after_frames": 2400
    },
    {
      "id": "S002",
      "source": {"path": "audio/original.wav", "start_frame": 48000, "end_frame": 96000},
      "pause_after_frames": 2400,
      "edit": {
        "replacement": {"path": "audio/corrected.wav", "start_frame": 0, "end_frame": 36000},
        "pause_after_frames": 4800,
        "speed": 1.1,
        "gain_db": -3.0
      }
    }
  ]
}
```

프레임은 같은 시점의 모든 채널 샘플을 포함한다. 범위는 `[start_frame, end_frame)`이며 정수만 허용한다. `pause_after_frames`는 생략하면 0이다. `edit.replacement`를 생략하면 원본 구간을 사용하고, `edit.pause_after_frames`를 생략하면 원래 쉼을 유지한다. 문장 ID는 고유해야 하며 영문·숫자로 시작하는 1~64자리 영문·숫자·하이픈·밑줄이다.

`source`는 항상 유지한다. 교체할 때는 `edit.replacement`에 새 구간을 기록한다. 전체 파일의 무음 검출이나 자동 트리밍을 적용하지 않는다. 지원하지 않는 키는 오류로 처리해 적용되지 않은 요청을 성공으로 보고하지 않는다.

## 속도와 음량

| 항목 | 허용 값 | 기본값 | 의미 |
|---|---|---|---|
| `edit.speed` | 유한한 숫자 0.5~2.0 | 1.0 | 1보다 크면 빠르게, 작으면 느리게 처리 |
| `edit.gain_db` | 유한한 숫자 -24~12 | 0.0 | 양수는 증폭, 음수는 감쇠, 단위 dB |

숫자 문자열과 불리언은 허용하지 않으며 NaN·Infinity도 거부한다. 속도·음량은 `edited` 모드에서 선택한 음성 구간에 적용한다. 교체 구간이 있으면 교체 구간에 적용하며, 문장 뒤 쉼의 프레임 수에는 속도 배율을 적용하지 않는다.

속도 처리는 로컬 FFmpeg의 `atempo`를 사용한 후 요청한 음량을 적용한다. 음량만 변경하면 표준 라이브러리로 PCM16 샘플을 처리하며 FFmpeg를 실행하지 않는다. 속도 1.0·음량 0.0 dB인 구간도 효과를 실행하지 않고 PCM을 그대로 복사한다. `baseline`은 모든 `edit` 효과와 교체·쉼 변경을 적용하지 않는다.

출력은 PCM16이다. 증폭 또는 효과 처리 결과가 표현 범위를 벗어나면 `clipping` 오류를 반환한다. 자동으로 포화시키거나 전체 음량을 낮추지 않는다. 속도 변경은 새로운 샘플을 계산하는 처리이므로 해당 구간의 PCM 보존을 보장하지 않는다. 피치와 말소리의 자연스러움은 별도 청취 대상이다.

속도 변경 결과의 실제 길이는 명목 배율로 계산한 길이와 다를 수 있다. 이를 맞추기 위해 음성을 자르거나 무음을 덧붙이지 않으며, 시간맵과 A/B 위치는 실제 결과의 프레임 수로 정한다.

## 입력 제한

- `schema_version`은 정수 1이고, 샘플레이트는 8,000~192,000 Hz이다.
- 채널 수는 1 또는 2, `sample_width`는 2이다.
- 모든 입력의 샘플레이트·채널 수·샘플 폭은 프로젝트와 일치해야 한다.
- 입력 WAV와 프로젝트 JSON은 일반 파일이어야 하며 FIFO·디렉터리·장치 파일을 거부한다.
- 경로는 프로젝트 JSON의 부모 디렉터리 기준 상대 경로이다. 절대 경로와 프로젝트 밖으로 나가는 경로·심볼릭 링크를 거부한다.
- 원본 및 교체 구간은 0 이상, 끝은 시작보다 크며 실제 WAV 프레임 범위 안에 있어야 한다.
- 프로젝트 JSON은 최대 2 MiB, 문장은 1~10,000개이다. 출력은 RIFF WAV 크기 한도 안에 있어야 한다.

## CLI

```bash
voice-editor inspect audio/example.wav
voice-editor validate project.json
voice-editor render project.json --output-dir outputs/edit-001
voice-editor render project.json --mode baseline --output-dir outputs/baseline-001
voice-editor compare project.json --sentence S002 --context 1 --gap-ms 500 --output-dir outputs/compare-001
```

`render`의 기본 모드는 `edited`다. `baseline`은 모든 문장의 원본 구간과 원래 쉼을 조립한다. 속도·음량은 새 CLI 옵션 없이 프로젝트 JSON으로 지정한다. 출력 디렉터리는 새 경로여야 한다. 기존 디렉터리·파일을 덮어쓰지 않는다.

`render`는 `audio.wav`, `timeline.json`, `report.json`을 만든다. 시간맵에는 문장 ID, speech/pause 구분, 원본 파일·입력 프레임과 출력 프레임 범위를 기록한다. 효과를 적용한 speech 항목에는 `effects: {"speed": ..., "gain_db": ...}`도 기록한다. 최종 입력·출력 경계는 모두 정수 프레임이다.

`compare`는 대상과 앞뒤 `context`개 문장을 포함하며 `context`는 0~5이다. `before.wav`, `after.wav`, `ab.wav`, `comparison.json`을 만든다. `ab.wav`는 수정 전 → 지정 무음 → 수정 후 순서이며 `gap-ms`는 0~10,000의 정수다. 비교 구간과 A/B 시작·끝 프레임은 결과 JSON에 기록한다.

## 검증 단계와 확정 길이

`validate`는 스키마와 입력을 확인하며 효과를 렌더링하지 않는다. 다음 필드를 구분해 사용한다.

| 필드 | 의미 |
|---|---|
| `baseline_frames` | 원본 조립본의 정확한 프레임 수 |
| `edited_frames` | 속도 변경이 없으면 정확한 정수, 비기본 속도가 하나라도 있으면 `null` |
| `edited_frames_exact` | `edited_frames`가 확정된 값인지 나타내는 불리언 |
| `estimated_edited_frames` | 배율에 따른 명목 길이를 반올림한 계획용 프레임 수 |
| `requires_ffmpeg` | 수정본의 비기본 속도 처리에 FFmpeg가 필요한지 나타내는 불리언 |

`validate` 성공은 FFmpeg 실행이나 실제 효과 출력의 성공을 뜻하지 않는다. `edited_frames_exact`가 `false`이면 자막이나 다음 구간의 확정 위치에 추정치를 사용하지 않는다. 렌더링 결과의 `total_frames`와 `timeline.json`, 비교 결과의 A/B 프레임 경계를 사용한다.

## 결과와 실패

성공 결과는 `schema_version: 1`, `status: "ok"`인 JSON이다. 사용 가능한 명령의 처리 오류는 JSON 오류와 종료 코드 1로 반환한다. 잘못된 CLI 사용법은 종료 코드 2와 표준 오류 메시지로 반환한다.

속도 처리의 FFmpeg 실행 제한은 영향받는 문장마다 60초다. 관련 오류 코드는 `ffmpeg_not_found`, `ffmpeg_timeout`, `ffmpeg_failed`다. 효과 결과가 비어 있거나 손상되면 `invalid_audio`, PCM 범위를 초과하면 `clipping`, 출력 크기 한도를 넘으면 `output_too_large`를 반환한다. 임시 속도 출력은 명목 프레임 수에 2초를 더한 안전 한도를 두며, 한도에 도달하면 실패로 처리한다. 제한으로 잘린 결과를 성공으로 게시하지 않는다. 오류가 발생한 작업은 완료 보고서를 게시하지 않는다.

원본 파일은 읽기 전용으로 사용한다. 출력은 임시 디렉터리에서 완성한 뒤 새 목적지를 독점 생성하고, 기존 파일을 덮어쓰지 않는 하드 링크로 게시한다. `report.json` 또는 `comparison.json`이 마지막에 생성되므로 이를 완료 표시로 사용한다. 디렉터리 전체가 한 번에 나타나는 방식은 아니다. 게시 실패 시 이 작업이 만든 파일만 확인해 정리하며 외부 파일은 보존한다. 하드 링크를 지원하지 않는 파일시스템에서는 실패를 반환한다.

원본의 전체 파일 해시를 결과에 기록하고, 처리 중 원본 변경이 발견되면 실패로 처리한다. 작업이 실패한 출력은 완료 결과로 남기지 않는다.

기술 검증 성공은 발음·억양·음색의 청취 승인을 의미하지 않는다. 생성 모델, 일반 형식 변환, 자막 재계산, 피치·크로스페이드 처리와 검수 원장은 0.4의 별도 명령으로 제공한다. 이 문장 편집 JSON에 임의 키를 추가하여 호출하지 않는다. 피치·크로스페이드·생성 결과는 형식을 맞춘 새 WAV 자산으로 준비한 뒤 `edit.replacement`로 연결한다. 전체 사용 절차는 [제작 안내](PRODUCTION_WORKFLOW.md)를 참고한다.
