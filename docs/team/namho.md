# Voice Focus · 융합·UI

마이크의 한국어 음성 인식 결과와 카메라의 입술 움직임을 같은 시간축에서 비교해 화자를 추정하고, 웹 화면에 자막을 전달하는 프로젝트입니다. 이 문서는 **이남호 담당 융합·UI 코드**를 설명합니다. 공통 안내는 [프로젝트 README](../../README.md)를 참고합니다.

> 문서 기준: 2026-12-10 · `stt_face_tracking_latest.py` 기준  
> 최신 실행 코드는 있지만, 저장소만 복제하면 전체 통합 실행에 필요한 프로젝트 모듈과 모델이 모두 준비되지는 않습니다. 아래 준비 항목을 확인하세요.

## 파일 구성

| 파일 | 용도 |
| --- | --- |
| [stt_face_tracking_latest.py](../../stt_face_tracking_latest.py) | 최신 통합 실행: STT, 얼굴 ID 추적, 입술·음성 동기화, 임시·확정 자막 |
| [stt_face_tracking_v5.py](../../stt_face_tracking_v5.py) | v5 통합 실행 · 구간별 화자 판정과 선택적 SpeechBrain 음성 매칭 |
| [stt_face_tracking_v5.ipynb](../../stt_face_tracking_v5.ipynb) | v5 코드 해설 · 14개 코드 구간과 한국어 설명 |
| [stt_face_tracking.py](../../stt_face_tracking.py) | 이전 통합 실행 버전. 최신판과 기본값·화자 판정 방식이 다름 |
| [stt_face_tracking.ipynb](../../stt_face_tracking.ipynb) | 실험용 노트북 |
| [speaker_matching.py](../../speaker_matching.py) | 공통 JSON 메시지로 실행하는 시간 겹침 기반 화자 매칭 |
| [speech_bubbles.py](../../speech_bubbles.py) | 가상 인물 3명의 한글 말풍선 이미지 데모 |
| [requirement.txt](../../requirement.txt) | Jetson Linux ARM64·Python 3.10 환경의 패키지 버전 목록 |
| [docs/message_format.md](../../docs/message_format.md) | 모듈 간 JSON 인터페이스 및 검토 사항 |
| [docs/voice_focus_examples.json](../../docs/voice_focus_examples.json) | 인물 6명·확정 발화 3건의 모의 메시지 |

## 빠른 시작

### 1. 통합 브랜치 내려받기

```bash
git clone --branch main --single-branch https://github.com/lnh24390/voice_focus.git
cd voice_focus
```

### 2. 장비 없이 화자 매칭 확인

Python 표준 라이브러리만 사용합니다.

```bash
python -X utf8 speaker_matching.py docs/voice_focus_examples.json
```

예상 출력:

```jsonl
{"person_id": 2, "text": "마이크 테스트"}
{"person_id": 4, "text": "안녕하세요"}
{"person_id": 1, "text": "지금부터 발표를 시작하겠습니다"}
```

### 3. 말풍선 UI 확인

```bash
python -m pip install opencv-python numpy Pillow
python speech_bubbles.py
```

기본 출력은 `speech_bubbles_demo.png`입니다. GUI 환경에서는 `--show`, 다른 한글 폰트는 `--font`, 저장 위치는 `--output`으로 지정합니다.

```bash
python speech_bubbles.py --font "/path/to/KoreanFont.ttf" --output demo.png
```

Windows에서는 맑은 고딕, Ubuntu·Jetson에서는 나눔고딕의 기본 경로를 탐색합니다. Ubuntu 계열에서 폰트가 없다면 `fonts-nanum`을 설치하거나 한글 TTF/TTC 경로를 전달합니다. Jetson에 OpenCV가 이미 구성되어 있다면 해당 설치를 사용합니다. `opencv-python-headless` 환경에서도 이미지 저장은 가능하지만 `--show`에는 GUI 지원 OpenCV가 필요합니다.

## 최신 통합 실행

### 필요한 프로젝트 모듈과 모델

마이크·웹캠 외에 아래 항목이 필요합니다. **현재 `main`에는 `stt_vad_stream.py`, `lip_speaker.py`, `Vision/face_tracking.py`가 없습니다.** 호환되는 전체 프로젝트 구성을 별도로 준비하고 Python import 경로에서 찾을 수 있게 해야 합니다.

| 항목 | 요구 기능 |
| --- | --- |
| `stt_vad_stream.py` | 모델 로드, VAD, 음량 보정, 확정 STT 및 `transcribe_preview`. 세그먼터의 `preview`도 필요 |
| `lip_speaker.py` | 음성 에너지 엔벨로프, 입술·음성 정렬 및 화자 점수 계산 |
| `Vision/face_tracking.py` | 웹 서버, 입술 프레임 이력, `publish_partial`·`publish_utterances`, SFace 및 랜드마크 연동 API |
| Whisper 모델 | `--model` 또는 `STT_MODEL_PATH`에 모델 이름/로컬 경로 지정 |
| 얼굴 랜드마크 모델 | `FACE_MODEL_PATH`에 `face_landmarker.task` 경로 지정 |
| SFace 모델 | 얼굴 ID 추적에 필수. `FACE_REID_MODEL_PATH`에 호환되는 SFace ONNX 모델 경로 지정 |

`main` 최신판의 `PROJECT_ROOT`는 **실행 파일이 있는 디렉터리**(`Path(__file__).resolve().parent`)입니다. 저장소 루트에 실행 파일이 있으므로 자동 모델 탐색은 저장소의 `data/`, `models/`, `docker/models/`를 기준으로 합니다. 다른 위치의 모델은 위 환경변수와 `--model`로 경로를 명시합니다. 환경변수는 실행 전에 설정하며, PyCharm에서는 실행 구성의 환경변수 항목에 지정합니다.

STT 모델은 `STT_MODEL_PATH` → `/models/faster-whisper-small` → `PROJECT_ROOT/models/hf/hub/models--Systran--faster-whisper-small`의 캐시 → `small` 순으로 탐색합니다. 자동 로컬 탐색에서는 `model.bin`, `config.json`, `tokenizer.json`을 확인합니다. `--offline` 실행 전 모델 파일을 준비해야 합니다.

### v5 코드 해설 노트북

[stt_face_tracking_v5.ipynb](../../stt_face_tracking_v5.ipynb)는 [v5 실행 코드](../../stt_face_tracking_v5.py)를 14개 코드 구간으로 나누고, 각 구간의 역할과 판정 조건을 한국어로 설명합니다. GitHub에서 미리 보거나 Jupyter에서 열어 위에서부터 읽을 수 있습니다.

v5는 긴 발화의 여러 구간에서 입술·음성 동기화를 다시 평가하고, 일부 구간에만 화자 근거가 있을 때 화자가 확인된 자막과 미확인 자막을 구분할 수 있습니다. SpeechBrain ECAPA 음성 매칭은 선택 기능입니다.

실시간 실행에는 위의 호환 모듈과 모델이 필요합니다. v5 스크립트의 자동 모델 탐색 기준은 스크립트가 있는 폴더의 상위 폴더입니다. 실제 위치에 맞춰 `STT_MODEL_PATH`, `FACE_MODEL_PATH`, `FACE_REID_MODEL_PATH`를 지정할 수 있습니다. 사용 옵션은 저장소 루트에서 `python stt_face_tracking_v5.py --help`로 확인합니다.

### 패키지 설치

`requirement.txt`는 범용 설치 목록이 아닙니다. CTranslate2는 아래 로컬 wheel, PyTorch·TorchVision·ONNX Runtime GPU는 ARM64 전용 wheel, Ultralytics는 지정된 Git 커밋을 참조합니다. Windows·x86_64 PC에는 플랫폼에 맞는 구성이 필요합니다.

Jetson의 Python 3.10 가상환경에서 다음 파일을 먼저 준비합니다.

```text
/tmp/ct2-wheel/ctranslate2-4.8.5-cp310-cp310-linux_aarch64.whl
```

```bash
python -m pip install -r requirement.txt
python -m pip check
```

CUDA 런타임·wheel 준비는 [Jetson Docker 안내](../../docker/README_v1.6.md)를 참고합니다. 마이크 입력에는 시스템 PortAudio 라이브러리도 필요합니다.

### 실행 명령

모든 명령은 실행 파일이 있는 저장소 루트 기준입니다.

```bash
# 추가 패키지 없이 옵션 확인
python stt_face_tracking_latest.py --help

# CTranslate2의 CUDA 장치·연산 모드 확인
python stt_face_tracking_latest.py --check-cuda

# sounddevice 및 PortAudio를 통한 마이크 장치 목록 확인
python stt_face_tracking_latest.py --list-devices

# 확정 자막만 표시하고 결과 저장
python stt_face_tracking_latest.py --host 127.0.0.1 --port 8765 --partial-interval 0 --out results.jsonl

# 마이크 지정 + 임시 자막 활성화(기본 간격 1.2초)
python stt_face_tracking_latest.py --mic-index 1 --host 127.0.0.1 --port 8765 --out results.jsonl

# CPU에서 STT 실행
python stt_face_tracking_latest.py --device cpu --compute-type int8 --partial-interval 0
```

`--device cpu`는 STT 장치 설정입니다. 비전·랜드마크·SFace의 실행 장치는 각 모듈과 런타임 설정을 따릅니다.

위 예시의 서버 주소는 `http://127.0.0.1:8765`입니다. 실제 화면·스트림 경로는 준비한 `Vision.face_tracking`의 라우트 정의에 따릅니다. 다른 장치에서 접속하려면 `--host 0.0.0.0`으로 실행하고 서버 장치의 IP 주소로 접속합니다. 포트를 생략하면 `Vision.face_tracking.PORT`를 사용합니다.

### 주요 옵션

| 옵션 | 최신판 기본값 | 설명 |
| --- | --- | --- |
| `--model` | 환경변수·로컬 탐색 후 `small` | Whisper 모델 이름 또는 로컬 경로 |
| `--device` / `--compute-type` | `cuda` / `float16` | STT 추론 장치·연산 정밀도 |
| `--language` / `--beam-size` | `ko` / `1` | 인식 언어·빔 탐색 크기 |
| `--mic-index` / `--gain-db` | 자동 / `0` | 입력 마이크·입력 음량 보정(dB) |
| `--min-silence` | `0.30` | 발화 종료 판단 침묵 시간(초) |
| `--partial-interval` | `1.2` | 임시 자막 갱신 시도 간격(초). `0`이면 비활성화 |
| `--max-seg` | `15.0` | 최대 발화 구간 길이(초) |
| `--av-offset-ms` | `0` | 영상이 음성보다 늦으면 양수로 보정(ms) |
| `--offline` | 비활성화 | 로컬 모델만 사용 |
| `--out` | 미설정 | 확정 결과 JSONL 저장 경로 |
| `--host` / `--port` | `0.0.0.0` / `vision.PORT` | 웹 서버 바인딩 주소·포트 |

### 처리 방식과 최신판 변경 내용

1. **공통 시간축**: PortAudio의 ADC 시간차로 오디오 샘플 획득 시각을 추정하고, 비전의 `session_start_ns` 기준 초 단위로 변환합니다. 최근 최대 7개 시계 원점의 중앙값을 사용해 장시간 오디오 시계 편차를 보정합니다.
2. **오디오 수집·인식 분리**: 마이크/VAD와 STT를 별도 작업 스레드로 실행합니다. 확정 작업을 우선 처리하고 임시 작업은 최신 1개만 보관합니다. 오래된 임시 작업이나 확정 작업이 대기 중인 임시 인식은 건너뜁니다.
3. **얼굴 ID 추적**: 기본 비전 트래커를 `FaceEmbeddingTracker`로 교체하고 SFace 얼굴 임베딩을 비교합니다. 새 ID는 두 시점의 일치하는 관측 후 부여하며, 기존 얼굴과의 매칭이 모호하면 ID 부여를 보류합니다. 실제 이름 등록 기능은 이 파일에 없습니다.
4. **비전 연산 구성**: 얼굴 1명 추적용 랜드마커와 다중 얼굴 탐색을 조합하며, 단일 얼굴 추적 중에도 약 300ms 간격으로 전체 탐색을 시도합니다. SFace의 ONNX Runtime CUDA 가속을 시도하고, 실패하면 기존 OpenCV CPU 인식기를 사용합니다.
5. **화자 판정**: 확정 STT의 단어 시각을 활용하고, 유효하지 않으면 세그먼트 시각 등을 사용합니다. 입 벌림 변화·음성 에너지와의 상관·발화/침묵 구간의 움직임 차이를 비교합니다. STT 추론 중 늦게 도착한 비전 프레임도 병합합니다.
6. **근거 부족 처리**: 입술 관측이 부족하거나 움직임·음성 동기화 근거가 약하거나 후보 간 차이가 작으면 `speaker_id: null`로 게시합니다. 발화 구간당 화자 1명 또는 미확인을 반환합니다.

임시 자막 간격은 처리 지연을 보장하는 값이 아닙니다. `--partial-interval 0`을 사용하면 기존의 확정 자막 중심 시연 구성을 유지할 수 있습니다.

### 출력과 지연 지표

`--out`에는 **확정 결과만** UTF-8 JSONL로 기록합니다. 파일은 실행 시 쓰기 모드(`w`)로 열리므로 기록을 보관하려면 실행마다 다른 파일명을 지정합니다.

| 필드 | 의미 |
| --- | --- |
| `start`, `end` | 세션 기준 오디오 구간 시작·끝(초) |
| `text`, `speaker_id` | 확정 텍스트와 추정 얼굴 ID. 화자 미확인 시 `null` |
| `scores`, `lip_reasons`, `lip_similarity` | 화자 분석 점수·판정 근거. 확률이나 정확도 수치로 해석하지 않음 |
| `session_start_ns` | 공통 단조 시계 기준점(ns). 실제 날짜·시각이 아님 |
| `latency` | 발화 작업 준비 시점부터 결과 게시 완료까지(초) |
| `end_to_publish_s` | 기록된 오디오 구간 끝부터 결과 게시 완료까지(초) |
| `proc` | 확정 작업을 STT 스레드가 꺼낸 뒤 결과 게시까지(초) |
| `stt_s` | 확정 STT 호출 시간(초) |
| `dur` | 오디오 구간 길이 `end - start`(초) |

`latency`만으로 VAD의 종료 대기를 포함한 지연을 판단할 수 없습니다. `end_to_publish_s`도 웹 브라우저에서 실제 자막이 그려질 때까지의 시간은 포함하지 않습니다. 이전 `stt_face_tracking.py`에는 `end_to_publish_s`가 없으며, 기본 빔 크기 `5`·종료 침묵 `0.45`초를 사용합니다.

### 오류 처리와 검증 범위

- 마이크 오버플로 시 기존 구간을 flush하고 VAD·오디오 시계 보정 이력을 재초기화합니다.
- 마이크 입력 중단, 작업 스레드 종료, 비전 중단을 감시해 서버 종료를 유도합니다. 수집한 작업 오류 또는 서버 시작 실패가 있으면 종료 코드 `1`을 반환합니다.
- 장치 분리 후 자동 재연결은 이 실행 파일에 구현되어 있지 않습니다.
- 실제 Jetson의 화자 식별 정확도, STT 정확도, P95 지연, 30분 안정성 및 장치 재연결 검증은 별도로 기록해야 합니다. 코드에 기능이 있다는 사실만으로 검증 완료로 표시하지 않습니다.

## 단독 모듈과 공통 인터페이스

### 시간 겹침 기반 화자 매칭

`speaker_matching.py`는 같은 세션의 `vision.frame`을 촬영 시각순으로 정렬하고, `mouth_moving: true`인 시간과 확정 발화의 `[start_ms, end_ms)`가 겹치는 길이를 인물별로 합산합니다. 각 프레임의 상태는 다음 프레임까지, 최대 50ms만 적용합니다. 유일한 최고 후보를 선택하며 동률·관측 없음은 `person_id: null`입니다. CLI는 확정 `stt.segment`만 처리합니다.

이 모듈은 모의 JSON을 사용하는 기본 구현이며, 최신 통합판의 SFace·입술/음성 상관 기반 판정과는 별도의 실행 경로입니다.

### 말풍선 UI 연동

폰트를 한 번 로드한 뒤 프레임마다 다음 함수를 호출합니다.

```python
font = load_korean_font()
draw_speech_bubbles(frame, vision_message["people"], captions, font)
```

`captions`는 `{person_id: "자막"}` 형식입니다. 함수는 원본 크기의 BGR 프레임에 직접 그리며, 오른쪽→왼쪽→위→아래 순서로 배치를 시도합니다. 본문은 최대 3줄이고, 인물 박스·기존 말풍선과 겹치지 않는 공간이 없으면 생략합니다. 이 데모 함수가 최신 웹 화면에 자동 연결되는 것은 아닙니다.

### 메시지 규격과 최신 결과의 차이

공통 규격의 상세 정의는 [docs/message_format.md](../../docs/message_format.md)를 기준으로 확인합니다. 해당 문서는 검토 의견이 반영된 인터페이스 초안이며, STT는 유효 발화마다 확정 메시지 1건(`is_final: true`)을 전송하도록 정의합니다. `end_ms`에는 종료 판단을 위한 무음 대기 시간을 포함하지 않습니다.

| 구분 | 공통 메시지·단독 매칭 | 최신 통합 실행 |
| --- | --- | --- |
| 시간 단위 | `capture_ms`, `start_ms`, `end_ms`: 밀리초 | `start`, `end`: 초 |
| 인물 식별 | `people[].person_id` / 결과 `person_id` | 결과 `speaker_id` |
| 비전 근거 | 인물 박스·`mouth_moving` | 얼굴 임베딩·입술 측정 이력 |
| 세션 식별 | `session_id` | 결과에 `session_start_ns` 기록 |
| 임시 자막 | 공통 STT 규격은 확정만 사용 | 선택적 웹 미리보기, JSONL에는 저장하지 않음 |

최신 통합 결과는 공통 `stt.segment` 메시지 형식으로 직접 출력되지 않습니다. 공통 규격으로 연결하려면 시간 단위, ID 대응, 세션 및 발화 ID를 변환하는 연결 처리가 필요합니다.

## 담당 업무와 일정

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
- [필드 정의](../../docs/message_format.md) · [6인 JSON 예시](../../docs/voice_focus_examples.json)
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
