# voice_focus

## 담당

| 번호 | 역할 | 이름 | 지점 |
| --- | --- | --- | :---: |
| 1 | Jetson | 임민호 |<https://github.com/lnh24390/voice_focus/tree/minho>
| 2 |	음성 | 이재용 |<https://github.com/lnh24390/voice_focus/tree/jeayong>
|3|	비전|	최모세 |<https://github.com/lnh24390/voice_focus/tree/mosae>
|4|	융합|	이남호 |<https://github.com/lnh24390/voice_focus/tree/namho>

### 공통 업무

아래는 작업표에서 담당이 **전원**으로 지정된 필수 업무입니다. 최신 진행 상태와 개인별 업무는 [Voice Focus 작업표](https://docs.google.com/spreadsheets/d/1VAoUZtMIKrxa0aBEbuFzzWiPScIsUTRI/edit?gid=1821804924#gid=1821804924)에서 확인할 수 있습니다.

| 일정 | 작업 위치 | 공통 업무 | 완료 기준 |
| --- | --- | --- | --- |
| Day 2 | Jetson | 게이트 1 점검 | Jetson에서 YOLO·MediaPipe·STT를 각각 실행하고 화면이나 로그를 남깁니다. 미달 항목은 원인을 정리하고 계획서의 대안을 협의합니다. |
| Day 4 | Jetson | 인터페이스·성능 목표값 합의 | 모듈 간 데이터 형식을 확정하고 지연 시간, 화자 매칭 정확도, FPS의 목표값을 합의합니다. |
| Day 4 | Jetson | 게이트 2 점검 | STT 방식을 한 가지로 결정하고 인터페이스 문서를 확정해 버전을 표시합니다. |
| Day 7 | PC | PC 통합 테스트 | 전체 파이프라인을 실행해 화자별 STT 텍스트가 말풍선에 표시되는지 확인하고, 발견한 문제를 모듈별 담당자에게 배정합니다. |
| Day 9 | Jetson | 3명 시연 점검 | 3명 시연 시나리오를 처음부터 끝까지 한 번 수행하고, 발견한 버그와 Day 10 수정 담당을 정리합니다. |
| Day 9 | Jetson | 게이트 3 점검 | Jetson에서 3명 시연이 동작하는지 확인합니다. 미달이면 Day 10~11 작업 범위 조정을 협의합니다. |
| Day 11 | PC | 문서화 시작 | 각자 맡은 모듈의 설명 초안을 작성합니다. |
| Day 12 | PC·Jetson | 문서화 마무리 | 실행 방법, 모듈 설명, 측정 결과를 한 문서로 정리합니다. |
| Day 12 | Jetson | 시연 리허설 | 시나리오대로 끝까지 한 번 시연하고 소요 시간과 보완할 부분을 기록합니다. |
| Day 12 | Jetson | 최종 시연·결과 정리 | 최종 시연을 마치고 지연 시간, 화자 매칭 정확도, 문자 오류율(CER) 비교 결과를 한 장으로 정리합니다. |

## 프로젝트 문서

- 실시간 자막 시스템의 개발 배경, 구성, 추진 일정과 검증 계획을 정리했습니다. [프로젝트 수행계획서](https://docs.google.com/document/d/1JeGlGCsKwL7tt9XcfGnl0qA_tdnhMQhP/edit#heading=h.5mtpw8vlgiji)
- 오디오·비전 융합 실시간 자막 프로토타입의 기능, 성능, 인터페이스와 검증 기준을 정리했습니다. [요구사항 명세서](https://docs.google.com/document/d/1G0p3e8qiZRAlw7C18ZzUILZIxEHK2cvl/edit#heading=h.bd299wrb2v53)

## 브랜치별 개발 현황 통합 (2026-12-09 기준)

> 이 문서는 프로젝트의 공통 진입점입니다. 각 팀원 브랜치의 README에 기록된 작업 내용과 자료 링크를 모아 안내합니다. **브랜치에만 있는 파일은 반드시 해당 브랜치 링크로 연결**하며, 이 문서에 소개되었다는 이유로 소스 코드가 `main`에 병합된 것은 아닙니다. 작업 일정은 완료 실적이 아닌 계획일 수 있습니다.

### 팀별 README 및 자료

| 담당 | 상세 README | 주요 작업·자료 |
| --- | --- | --- |
| 임민호 · Jetson | [`minho/README.md`](https://github.com/lnh24390/voice_focus/blob/minho/README.md) | Jetson 환경 구성, NVIDIA 런타임 Docker 컨테이너 실행 예시, 모델 동시 구동·최적화 작업 계획 |
| 이재용 · STT | [`jeayong/README.md`](https://github.com/lnh24390/voice_focus/blob/jeayong/README.md) | [STT 비교/CER](https://github.com/lnh24390/voice_focus/blob/jeayong/compare_stt.py), [Whisper 파인튜닝](https://github.com/lnh24390/voice_focus/blob/jeayong/finetune_whisper.py), [Zeroth 전처리](https://github.com/lnh24390/voice_focus/blob/jeayong/prepare_zeroth.py), [학습 환경 점검](https://github.com/lnh24390/voice_focus/blob/jeayong/check_train_env.py) |
| 최모세 · 비전 | [`mosae/README.md`](https://github.com/lnh24390/voice_focus/blob/mosae/README.md) | [인물 추적](https://github.com/lnh24390/voice_focus/blob/mosae/person_tracking.py), [얼굴 크롭](https://github.com/lnh24390/voice_focus/blob/mosae/face_crop_function.py), [입술 거리 실험](https://github.com/lnh24390/voice_focus/blob/mosae/lip_distance_test.py), [가림 시험](https://github.com/lnh24390/voice_focus/blob/mosae/occlusion_test.py), [추적·입술 JSON 출력](https://github.com/lnh24390/voice_focus/blob/mosae/tracking_lip_output.py) |
| 이남호 · 융합/UI | [`namho/README.md`](https://github.com/lnh24390/voice_focus/blob/namho/README.md) | [말풍선 데모](https://github.com/lnh24390/voice_focus/blob/namho/speech_bubbles.py), [발화자 매칭](https://github.com/lnh24390/voice_focus/blob/namho/speaker_matching.py), [초기 통합 실행 스크립트](https://github.com/lnh24390/voice_focus/blob/namho/stt_face_tracking.py), [최신 통합 실행 스크립트](stt_face_tracking_latest.py) |

### 현재까지 확인한 작업

**음성 인식(STT)**: `jeayong` 브랜치에 마이크 레벨 확인, 거리별 녹음, STT 백엔드 비교, 문자 오류율(CER) 평가, 소음 합성, 대화 분할, Whisper 전체 학습/LoRA 학습 및 평가 코드가 있습니다. [Zeroth-Korean 데이터 분할 보고서](https://github.com/lnh24390/voice_focus/blob/jeayong/data/manifests/zeroth_report.json)의 기록상 train 19,569개(45.4시간), dev 300개(0.72시간), test 457개(1.19시간)입니다. 단, test 문장 457개 중 416개가 train 문장과 일치한다고 기록되어 있으므로, 독립 평가의 근거로는 주의가 필요합니다. 파인튜닝 완료·성능 향상은 별도 로그로 확인해야 합니다.

**융합/UI**: `namho` 브랜치의 `speech_bubbles.py`는 3명의 가상 인물에 한글 말풍선을 표시하는 데모이고, `speaker_matching.py`는 확정된 음성 구간과 인물별 입 움직임 구간의 겹침으로 화자 ID를 추정합니다. `stt_face_tracking.py`는 실시간 마이크 VAD·faster-whisper STT·웹캠 입 움직임을 같은 시간축에 동기화하고 웹 출력/JSONL 저장을 연결하는 통합 실행 코드입니다. 이 파일은 `stt_vad_stream.py`, `lip_speaker.py`, `Vision/face_tracking.py` 모듈에 의존하므로 필요한 모듈이 함께 준비되어야 실행됩니다.

**비전/Jetson**: `mosae` 브랜치에는 YOLO11·ByteTrack 인물 추적, 얼굴 후보 크롭, 최대 5명의 MediaPipe 랜드마크, 거리별 유지율·FPS 기록, 가림 전후 ID 비교, 입술 좌표/MAR의 JSONL 진단 출력 코드가 있습니다. [전체 프레임·ROI 비교 실험](https://github.com/lnh24390/voice_focus/blob/mosae/lip_crop_comparison.py)도 포함됩니다. **`mouth_visible`은 사용자가 지정하는 수동 가림 레이블로 자동 발화 판정 `mouth_moving`과 다릅니다.** 비전 데이터의 `track_id`, `person_xyxy`, 타임스탬프는 공통 JSON 규약으로 변환해야 합니다. `minho` 브랜치에는 Jetson 설치 및 동시 구동 테스트 계획과 Docker 예시가 있습니다. 최종 FPS·지연·메모리·화자 인식률은 별도 실측 검증이 필요합니다.

## 최신 통합 실행 스크립트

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

### 인터페이스와 공통 예제

- [공통 JSON 메시지 정의](docs/message_format.md) — `vision.frame`, `stt.segment`, `session_id`, 인물 ID, 음성 구간 및 타임스탬프 등 모듈 간 메시지 규약.
- [6인 예시 JSON](docs/voice_focus_examples.json) — 통합 및 발화자 매칭에 사용하는 예제 메시지.
- [비전 브랜치 구현·실험 설명](https://github.com/lnh24390/voice_focus/blob/mosae/README.md) — 인물 추적, 입술 랜드마크, 가림 실험, JSONL 진단 데이터와 실행 주의사항.
- [STT 브랜치 인수인계·실험 자료](https://github.com/lnh24390/voice_focus/tree/jeayong) — 음성 비교, 학습 관련 스크립트와 데이터.
- [융합 브랜치 실행 절차](https://github.com/lnh24390/voice_focus/blob/namho/README.md#통합-실행--stt--얼굴-추적-stt_face_trackingpy) — 실행 옵션과 환경 의존성 설명.

**메시지 통합 주의:** 공통 메시지 규약의 `person_id`, `start_ms`/ `end_ms`와 통합 실행 스크립트의 `speaker_id`, `start`/ `end`(초 단위)는 그대로 같은 형식이 아닙니다. 최종 통합 전에 ID 의미와 밀리초/초 단위를 명시적으로 매핑해야 합니다. 확정 자막으로 연동할 때는 `--partial-interval 0`을 사용합니다.

### 문서 업데이트 원칙

- 각 담당자는 자기 브랜치에서 소스와 상세 README를 관리합니다.
- `main`은 역할·공통 일정·프로젝트 문서·브랜치별 현황을 연결하는 중앙 README로 유지합니다.
- 새로운 기능을 실제로 실행해 확인한 경우 사용 환경, 실행 명령, 측정 조건 및 결과를 담당 브랜치에 먼저 기록한 뒤 이곳에 요약합니다.
