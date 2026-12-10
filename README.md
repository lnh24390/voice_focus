# voice_focus
| 번호 | 역할 | 이름 |
| --- | --- | :---: |
| 1 | Jetson | 임민호 |
| 2 |	음성 | 이재용 |
|3|	비전|	최모세 |
|4|	융합|	이남호 |

## 담당 업무

**이남호 · 융합·UI**

| 일정 | 작업 위치 | 구분 | 할 일 | 완료 기준 | 선행 작업 |
| --- | --- | --- | --- | --- | --- |
| Day 1 | PC | 필수 | Git 저장소·브랜치 규칙 | 4명 모두 push에 성공하고 브랜치·커밋 규칙을 README에 기록 | — |
| Day 2 | PC | 필수 | 모듈 간 데이터 형식 초안 | 인물 ID·박스, 입 움직임 여부, STT 텍스트(시작·종료 시각) 형식을 문서 1쪽으로 정리 | Day 1 ④ |
| Day 3 | PC | 필수 | 말풍선 UI 초안 | OpenCV 오버레이로 가짜 데이터 말풍선이 얼굴 옆에 표시됨 | Day 2 ④ |
| Day 5 | PC | 필수 | 융합 모듈 구현 시작(발화자 매칭) | 음성 구간과 입 움직임의 시간 일치로 발화자를 고르는 골격이 돌아감 | 게이트 2 |
| Day 6 | PC | 필수 | 융합 모듈 완성 | 3명 기준으로 발화자 매칭 결과를 인물 ID로 출력 | Day 5 ④ |
| Day 8 | 보드 | 필수 | 시연 시나리오·오류 처리 | 시연 순서를 문서로 정리하고 입력 장치 오류 안내를 추가 | Day 7 통합 테스트 |
| Day 9 | 보드 | 필수 | 오류 처리 마무리 | 입력 장치를 뽑거나 얼굴이 없어도 프로그램이 종료되지 않음 | Day 8 ④ |
| Day 10 | 보드 | 필수 | UI·융합 버그 수정 | 시연 중 보인 표시 오류를 수정 | Day 9 ④ |
| Day 11 | PC | 필수 | 실행 방법·재현 절차 정리 | 처음 보는 사람이 문서만 보고 시연을 실행할 수 있음 | Day 10 ④ |

<details>
<summary>세부 작업 단계</summary>

**Day 1 · Jetson 라이브러리·컨테이너 설치 착수 (①와 짝)**

- ①과 함께 Jetson 설치를 진행하고 설치 명령을 기록하는 역할(①과 반씩)

**Day 1 · Git 저장소·브랜치 규칙**

- 저장소를 만들고 팀원 4명을 초대
- 브랜치 이름·커밋 메시지 규칙을 README에 작성
- 4명이 각자 테스트 파일을 push해 성공을 확인

**Day 2 · 모듈 간 데이터 형식 초안**

- 인물 ID·박스, 입 움직임 여부, STT 텍스트(시작·종료 시각) 필드를 정의
- JSON 예시 메시지를 작성
- [필드 정의](docs/message_format.md) · [6인 JSON 예시](docs/voice_focus_examples.json)
- ①②③에게 공유하고 의견을 받아 반영

**Day 3 · 말풍선 UI 초안**

- OpenCV로 박스 옆에 말풍선을 그리는 함수를 작성
- 가짜 텍스트 3개를 3명에게 표시
- 한글 폰트와 글자 가독성을 확인

**Day 5 · 융합 모듈 구현 시작(발화자 매칭)**

- 입력을 정함: 인물별 입 움직임 시계열, 발화 구간
- 발화 구간과 시간 겹침이 가장 큰 인물을 고르는 골격 작성
- 선택 결과를 인물 ID와 텍스트로 출력

**Day 6 · 융합 모듈 완성**

- 3명 시나리오 데이터로 발화자 매칭을 테스트
- 동시 발화 처리 방식을 정함(예: 겹침이 가장 큰 1명)
- 인물 ID가 맞게 출력되는지 확인

**Day 8 · 시연 시나리오·오류 처리**

- 시연 순서(소개→발화)를 대본으로 작성
- 마이크·카메라 연결 오류 안내 표시를 추가
- 대본을 따라 한 번 돌려보기

**Day 9 · 오류 처리 마무리**

- 마이크를 뽑아도 프로그램이 종료되지 않는지 확인
- 얼굴이 없을 때도 화면이 유지되는지 확인

**Day 10 · UI·융합 버그 수정**

- 시연 중 보인 표시 오류 목록을 정리
- 하나씩 수정하고 다시 확인

**Day 11 · 실행 방법·재현 절차 정리**

- 실행 명령과 준비물(장비·폴더)을 문서로 정리
- 팀원 1명이 문서만 보고 실행해 보기

</details>

공통 업무와 최신 진행 상태는 [Voice Focus 작업표](https://docs.google.com/spreadsheets/d/1VAoUZtMIKrxa0aBEbuFzzWiPScIsUTRI/edit?gid=1821804924#gid=1821804924)에서 확인할 수 있습니다.


## Day 3 · 말풍선 UI 데모

[speech_bubbles.py](speech_bubbles.py)는 카메라 없이 가상 인물 3명의 OpenCV 프레임을 만들고, 각 추적 박스 옆에 한글 자막을 그립니다.

| 추적 ID | 데모 자막 |
| --- | --- |
| 1 | 마이크 테스트 |
| 2 | 안녕하세요 |
| 3 | 지금부터 발표를 시작하겠습니다 |

```bash
python -m pip install opencv-python numpy Pillow
python speech_bubbles.py
```

저장소 루트에서 실행하면 `speech_bubbles_demo.png`가 생성됩니다. GUI 환경에서는 `--show`로 창을 열 수 있습니다. PyCharm에서는 `speech_bubbles.py`를 실행하면 됩니다.

Windows에서는 맑은 고딕을, Ubuntu·Jetson에서는 `fonts-nanum` 패키지의 나눔고딕을 기본 경로에서 찾습니다. 다른 한글 TTF/TTC는 `--font "/path/to/font.ttf"`로 지정할 수 있습니다. OpenCV가 설치된 Jetson 환경에서는 기존 OpenCV를 사용할 수 있습니다.

통합할 때는 폰트를 한 번 로드하고 `draw_speech_bubbles(frame, vision_message["people"], captions, font)`를 프레임마다 호출합니다. `captions`는 화자 매칭 결과로 만든 `{person_id: str}` 매핑입니다. 함수는 원본 크기의 BGR 프레임에 직접 그립니다. 오른쪽, 왼쪽, 위, 아래 순으로 배치 후보를 확인하고 박스와 기존 말풍선을 피합니다. 본문은 최대 세 줄이며, 공간이 부족해 배치할 수 없는 말풍선은 생략합니다.

## Day 5 · 융합 모듈 초안

[speaker_matching.py](speaker_matching.py)는 인물별 입 움직임과 확정 STT 발화 구간을 비교해, 발화마다 화자 ID와 인식 텍스트를 JSON 한 줄로 출력합니다.

| 입력 메시지 | 사용하는 필드 |
| --- | --- |
| `vision.frame` | `session_id`, `capture_ms`, `people[].person_id`, `people[].mouth_moving` |
| `stt.segment` | `session_id`, `start_ms`, `end_ms`, `is_final`, `text` |

1. 같은 세션의 비전 프레임을 촬영 시각순으로 정렬합니다.
2. 각 프레임의 입 움직임 상태를 다음 프레임까지, 기본값으로 최대 50ms만 적용합니다.
3. `mouth_moving: true`인 시간과 확정 발화 구간 `[start_ms, end_ms)`이 겹치는 길이를 인물별로 합산합니다.
4. 겹친 시간이 가장 긴 인물의 `person_id`와 STT `text`를 출력합니다. 동률이거나 겹친 시간이 없으면 `person_id`는 `null`입니다.

저장소 루트에서 [6인 예제 JSON](docs/voice_focus_examples.json)의 경로를 지정해 실행합니다. Python 표준 라이브러리만 사용합니다.

```bash
python -X utf8 speaker_matching.py docs/voice_focus_examples.json
```

```jsonl
{"person_id": 2, "text": "마이크 테스트"}
{"person_id": 4, "text": "안녕하세요"}
{"person_id": 1, "text": "지금부터 발표를 시작하겠습니다"}
```

예제 발화 3건에서 위 결과를 확인했습니다. 모의 프레임으로 시간 겹침, 동률, 입 움직임 판단 불가를 확인했습니다. 카메라와 마이크를 연결한 실시간 검증은 후속 통합 단계에서 진행합니다.

## 통합 실행 · STT + 얼굴 추적 (`stt_face_tracking.py`)

[stt_face_tracking.py](stt_face_tracking.py)는 **마이크 실시간 음성 인식(STT)**과 **웹캠 얼굴 추적/입 움직임 분석**을 하나의 세션에서 실행하고, 음성 구간과 영상 시각을 맞춰 화자를 추정하는 통합 실행 스크립트입니다.

### 처리 흐름

1. `sounddevice`로 모노 마이크 오디오를 수집하고 `stt_vad_stream`의 VAD로 발화 구간을 나눕니다. 시작할 때 짧은 주변 소음 보정 구간이 있습니다.
2. `faster-whisper` 기반 STT 모듈에서 확정된 발화 텍스트와 단어별(가능한 경우) 시간 정보를 얻습니다. 단어 시각이 유효하지 않으면 세그먼트 시각을 대신 사용합니다.
3. `Vision.face_tracking`에서 수집된 입 움직임 프레임을 음성 구간과 동기화합니다. 카메라가 늦게 도착할 경우 `--av-offset-ms`로 보정합니다.
4. `lip_speaker`의 `speaker_turns`, `speech_envelope`로 화자 후보를 분석하고 결과를 영상 웹 스트림에 전달합니다.
5. 확정 결과를 터미널에 출력하며 `--out`을 지정하면 발화별 JSONL로 저장합니다. 화자를 확정할 수 없으면 `speaker_id: null`이 가능합니다.

### 2026-12-09 · 통합 실행 코드 추가

- 오디오 수집/VAD와 STT 추론을 별도 작업 스레드로 실행하고 `queue.SimpleQueue`로 발화 데이터를 전달합니다.
- `monotonic_ns()`와 PortAudio의 ADC 시간차를 이용해 첫 오디오 샘플을 비전 세션의 공통 시간축(초)으로 변환합니다.
- STT 추론 중 추가로 도착한 입 움직임 프레임도 병합하여 화자 추정에 반영합니다.
- 단어별 타임스탬프와 음성 에너지 엔벨로프를 화자 구간 분석에 전달하며, 단어 시각이 유효하지 않으면 세그먼트 시각으로 대체합니다.
- 마이크 입력 오버플로 발생 시 기존 발화 구간을 flush하고 VAD를 재초기화합니다. 작업 스레드 종료 또는 비전 중단 시 웹 서버도 종료하며 오류가 있으면 종료 코드 1을 반환합니다. 자동 장치 재연결은 이 파일에서 구현하지 않습니다.

| 성능 기록 필드 | 측정 기준 |
| --- | --- |
| `latency` | 발화 데이터 준비 시점부터 결과 게시 완료까지 (VAD 종료 대기 전체를 포함하는 지표는 아님) |
| `proc` | STT 작업의 큐 수신 이후 결과 게시까지 |
| `stt_s` | STT 호출 소요 시간 |
| `dur` | 화자별 발화 구간 길이 |

현재 상태: 통합 실행 코드 업로드. 실제 Jetson 장치에서의 실행, 화자 식별 정확도, 지연 및 장시간 안정성 검증은 별도 수행이 필요합니다.

### 실행 환경 및 주의사항

- Python 3 환경에서 실행하며, 마이크·카메라가 연결되어 있어야 합니다.
- 이 파일에서 사용하는 외부 패키지는 `sounddevice`(PortAudio), STT 모델용 `faster-whisper`/`ctranslate2`, 비전 서버용 OpenCV·FastAPI·Uvicorn 등입니다. **정확한 설치 목록은 각 모듈의 의존성에 따릅니다.**
- **직접 import하는 프로젝트 모듈**: `stt_vad_stream.py`, `lip_speaker.py`, `Vision/face_tracking.py`. 현재 `namho` 브랜치 루트에는 이 모듈들이 없으므로, 통합 코드와 호환되는 버전을 추가하거나 Python import 경로에 제공해야 실행할 수 있습니다. 이 스크립트 하나만 내려받아서는 실행되지 않습니다.
- 기본 STT 모델은 `small`, 언어는 `ko`, 장치는 `cuda`, 연산 모드는 `float16`입니다. GPU가 없으면 설치된 STT 실행 환경에 맞춰 `--device cpu --compute-type int8` 등을 지정합니다.
- `--offline`은 이미 내려받은 로컬 모델을 사용할 때 선택합니다. 초기 모델 다운로드가 필요한 경우 인터넷 연결이 필요할 수 있습니다.

### 실행 예시

```bash
# CUDA 지원 여부 확인(ctranslate2 필요)
python stt_face_tracking.py --check-cuda

# 마이크 장치 번호 확인(sounddevice 필요)
python stt_face_tracking.py --list-devices

# 기본 실행: 한국어 / small / CUDA float16
python stt_face_tracking.py

# 마이크 지정 + STT 결과 파일 저장 + 웹 포트 지정
python stt_face_tracking.py --mic-index 1 --out results.jsonl --port 8765

# CPU 사용 예시
python stt_face_tracking.py --device cpu --compute-type int8
```

서버가 정상적으로 시작되면 기본 포트는 `Vision.face_tracking.PORT` 값이며(해당 모듈의 설정에 따름),, `--host` 기본값은 `0.0.0.0`입니다. 브라우저 접속 경로와 화면 구성은 `Vision.face_tracking` 모듈의 라우트 정의를 따릅니다. 외부 네트워크에 공개할 경우 접근 제한을 설정하세요.

| 주요 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--model` | `STT_MODEL_PATH` 또는 `small` | STT 모델 이름/로컬 경로 |
| `--device`, `--compute-type` | `cuda`, `float16` | 추론 장치/연산 정밀도 |
| `--language`, `--beam-size` | `ko`, `5` | 인식 언어/빔 탐색 크기 |
| `--mic-index`, `--gain-db` | 자동, `0` | 입력 마이크/음량 보정 |
| `--min-silence`, `--max-seg` | `0.45`, `15.0` | VAD 종료 침묵·최대 발화 길이(초) |
| `--av-offset-ms` | `0` | 영상이 오디오보다 늦을 때 양수로 보정(ms) |
| `--out` | 미설정 | 발화 결과 JSONL 파일 경로 |
| `--host`, `--port` | `0.0.0.0`, `PORT` 또는 `8000` | 비전 웹 서버 바인딩 |

JSONL 출력에는 `start`, `end`, `text`, `speaker_id`, `scores`, `lip_reasons`, `lip_similarity`, `latency`, `proc`, `stt_s`, `dur`, `session_start_ns` 등이 포함됩니다. 시간 구간은 초 단위이고, `latency`, `proc`, `stt_s`, `dur` 역시 초 단위입니다. 실제 장치에서의 동작·정확도·지연 시간은 별도로 검증해야 합니다.

## 최신 통합 실행 스크립트

### Jetson Python 패키지

[`requirement.txt`](requirement.txt)는 Jetson의 Linux ARM64·Python 3.10 환경에서 사용한 패키지 버전 목록입니다. PyTorch, TorchVision, ONNX Runtime GPU는 ARM64 전용 wheel을 사용하며, Ultralytics는 지정된 Git 커밋에서 설치됩니다. Windows나 x86_64 PC에서는 플랫폼에 맞는 패키지 구성이 필요합니다.

Jetson에서 CTranslate2의 `ctranslate2-4.8.5-cp310-cp310-linux_aarch64.whl`을 `/tmp/ct2-wheel/`에 준비한 뒤, Python 3.10 가상환경에서 저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirement.txt
python -m pip check
python stt_face_tracking_latest.py --check-cuda
```

wheel 준비와 CUDA 런타임 구성은 [Jetson Docker 안내](https://github.com/lnh24390/voice_focus/blob/minho/docker/README_v1.6.md)를 참고합니다. 마이크 사용에는 시스템 PortAudio 라이브러리도 필요합니다. 패키지 목록과 함께 카메라 모델, STT 모델 및 실행 스크립트가 요구하는 프로젝트 모듈을 준비해야 합니다.


[`stt_face_tracking_latest.py`](stt_face_tracking_latest.py)는 마이크 음성을 `faster-whisper`로 인식하고, 웹캠의 입 움직임과 음성을 동기화해 화자를 추정합니다. 웹 화면에 임시·확정 자막을 표시하며, 화자 근거가 부족하면 확정 결과의 `speaker_id`가 `null`일 수 있습니다. `--out`은 확정 결과를 JSONL로 저장합니다.

전체 실행에는 마이크·웹캠, `sounddevice`/PortAudio, `faster-whisper`/CTranslate2와 비전 의존성(OpenCV·MediaPipe·FastAPI·Uvicorn)이 필요합니다. `transcribe_preview`를 제공하는 `stt_vad_stream.py`, `lip_speaker.py`, `publish_partial`을 지원하는 `Vision/face_tracking.py`의 호환 버전을 Python import 경로에 준비해야 합니다. 이 세 모듈은 현재 저장소에 포함되어 있지 않습니다. 오프라인 실행 시 `--model`에 로컬 Whisper 모델 경로를 전달하고, 필요하면 `FACE_MODEL_PATH`에 얼굴 랜드마크 모델 경로를 지정합니다.

```bash
python stt_face_tracking_latest.py --help
python stt_face_tracking_latest.py --check-cuda
python stt_face_tracking_latest.py --list-devices
python stt_face_tracking_latest.py --host 127.0.0.1 --port 8765 --partial-interval 0 --out results.jsonl
```

- STT 기본값은 한국어(`ko`), `cuda`/`float16`, 빔 크기 `1`입니다. 지정 모델이 없으면 로컬 `faster-whisper-small`을 탐색하고, 발견되지 않으면 `small`을 사용합니다. CPU 실행은 `--device cpu --compute-type int8`을 지정합니다.
- 임시 자막은 기본 1.2초 간격으로 갱신을 시도합니다. 위 예시처럼 `--partial-interval 0`을 지정하면 확정 자막만 사용합니다. `--av-offset-ms`는 영상이 오디오보다 늦을 때 양수로 지정합니다.
- JSONL의 `start`·`end`는 세션 기준 초이며 `end_to_publish_s`는 음성 구간 끝부터 게시까지의 시간입니다.

`namho` 브랜치 루트에서 실행할 때 프로젝트 모델의 경로를 `--model`과 `FACE_MODEL_PATH`로 명시할 수 있습니다.

## Voice Focus 모듈 간 JSON 메시지

상태: Day 2 검토 초안

비전 모듈은 카메라 프레임마다 `vision.frame`을, 음성 모듈은 잠정 또는 확정 자막이 나올 때마다 `stt.segment`를 융합 모듈로 보냅니다. 메시지 하나는 UTF-8 JSON 객체 하나입니다. [6인 예시 파일](voice_focus_examples.json)의 배열은 여러 메시지를 한 파일에서 읽기 위한 형식입니다.

| 메시지 | 필드 | 자료형 | 의미 |
| --- | --- | --- | --- |
| 공통 | `type` | 문자열 | `vision.frame` 또는 `stt.segment` |
| 공통 | `session_id` | 문자열 | 한 번의 통합 실행을 식별하는 값. 두 모듈이 공유하며 재실행 시 새로 발급 |
| 비전 | `capture_ms` | 0 이상의 정수 | 영상 프레임을 획득한 시각 |
| 비전 | `frame_width`, `frame_height` | 양의 정수 | 인물 박스가 참조하는 원본 프레임의 너비·높이(px) |
| 비전 | `people` | 객체 배열 | 이 프레임에서 검출·추적된 인물. 대상이 없으면 `[]` |
| 비전 | `people[].person_id` | 양의 정수 | 세션 안에서 유지하는 추적 ID. 한 프레임 안에서 중복 금지. 다른 사람에게 재사용하지 않음 |
| 비전 | `people[].bbox_xyxy` | 정수 4개 배열 | 인물 전체 박스 `[x1, y1, x2, y2]`. 원점은 영상 왼쪽 위. `0 ≤ x1 < x2 ≤ frame_width`, `0 ≤ y1 < y2 ≤ frame_height`. 오른쪽·아래 경계는 범위에서 제외 |
| 비전 | `people[].mouth_moving` | 불리언 또는 `null` | 최근 연속 프레임에서 입이 움직였으면 `true`, 움직이지 않았으면 `false`, 가림·랜드마크 누락 등으로 판단할 수 없으면 `null` |
| STT | `utterance_id` | 양의 정수 | 세션 안의 발화 ID. 같은 발화의 잠정·확정 메시지에서 동일한 값 사용 |
| STT | `text` | 문자열 | 한국어 인식 텍스트 전체. 잠정 메시지가 올 때마다 같은 발화의 이전 텍스트를 교체 |
| STT | `start_ms` | 0 이상의 정수 | 마이크 오디오에서 VAD가 추정한 발화 시작 시각. 같은 발화 ID의 예시에서는 동일하게 유지 |
| STT | `end_ms` | 정수 또는 `null` | 잠정 메시지는 `null`, 확정 메시지는 오디오의 발화 종료 시각. 확정 구간은 `[start_ms, end_ms)`이며 `end_ms > start_ms` |
| STT | `is_final` | 불리언 | 잠정 `false`, 확정 `true`. 확정된 발화에 대해 뒤늦게 도착한 잠정 메시지는 무시 |

모든 시각은 동일한 `session_id`의 공통 시작점부터 흐른 밀리초입니다. 동일 장비에서는 통합 실행부가 단조 시계 기준점을 공유하고, 오디오 샘플과 프레임 획득 시각을 그 기준으로 변환합니다. 별도 장비에서 오디오와 영상을 수집할 경우 시간축을 먼저 동기화해야 합니다.

융합 모듈은 같은 세션의 발화 구간과 비전 시계열을 맞추고 `mouth_moving: true`를 화자 후보의 근거로 사용합니다. 단일 마이크에서 후보가 동률이거나 근거가 부족하면 화자 미확정으로 표시합니다. 예시에는 발화마다 비전 프레임 1개를 넣었으며, 실제 융합에는 연속 프레임을 사용합니다.
