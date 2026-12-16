# voice_focus

## 시연 영상

여러 참가자가 차례로 한국어 문장과 숫자가 포함된 문장을 읽습니다. 웹 화면은 얼굴 추적 ID와 인식 자막을 함께 표시하고, 화자를 고르기 어려운 발화에는 `화자 미확인`을 표시합니다.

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

## 발표·시연 자료와 STT 압축본

GitHub Releases에 올라온 발표 자료, 시연·테스트 영상, STT 압축본을 아래에서 확인할 수 있습니다. [전체 태그](https://github.com/lnh24390/voice_focus/tags) · [전체 릴리스](https://github.com/lnh24390/voice_focus/releases)

| 태그 | 자료 | 다운로드 |
| --- | --- | --- |
| [`ppt`](https://github.com/lnh24390/voice_focus/releases/tag/ppt) | 프로젝트 발표 자료 (PowerPoint) | [default.pptx](https://github.com/lnh24390/voice_focus/releases/download/ppt/default.pptx) |
| [`vidio`](https://github.com/lnh24390/voice_focus/releases/tag/vidio) | 시연·테스트 영상 3개. 릴리스에서 `camera_test.webm`을 시청용으로 안내합니다. | **[camera_test.webm](https://github.com/lnh24390/voice_focus/releases/download/vidio/camera_test.webm)** · [2026-12-11.113958.mp4](https://github.com/lnh24390/voice_focus/releases/download/vidio/2026-12-11.113958.mp4) · [TEST.mp4](https://github.com/lnh24390/voice_focus/releases/download/vidio/TEST.mp4) |
| [`zip`](https://github.com/lnh24390/voice_focus/releases/tag/zip) | STT 자료 ZIP 5개 (총 약 8.94 GB) | [STT_01_of_05.zip](https://github.com/lnh24390/voice_focus/releases/download/zip/STT_01_of_05.zip) · [STT_02_of_05.zip](https://github.com/lnh24390/voice_focus/releases/download/zip/STT_02_of_05.zip) · [STT_03_of_05.zip](https://github.com/lnh24390/voice_focus/releases/download/zip/STT_03_of_05.zip) · [STT_04_of_05.zip](https://github.com/lnh24390/voice_focus/releases/download/zip/STT_04_of_05.zip) · [STT_05_of_05.zip](https://github.com/lnh24390/voice_focus/releases/download/zip/STT_05_of_05.zip) |

STT 자료 전체는 `zip` 릴리스에서 01~05번 파일을 모두 내려받으면 됩니다. `vidio` 릴리스에도 같은 01·02번 ZIP 파일이 첨부되어 있습니다.

## 통합 저장소 구성

`main`에 Jetson, STT, 비전, 융합/UI의 코드와 문서, 저장소에 등록된 STT 평가 자료를 모았습니다. 각 구성요소의 실행 환경과 진행 상태는 담당 문서에서 확인할 수 있습니다.

### 팀별 문서 및 실행 파일

| 담당 | 상세 README | 주요 작업·자료 |
| --- | --- | --- |
| 임민호 · Jetson | [담당 문서](docs/team/minho.md) | [Jetson 장치 및 사양](docs/team/minho.md#장치-및-사양), [Jetson Docker 설치](docker/README_v1.6.md), [통합 실행 런처](run_av_caption.sh), [카메라·마이크 점검](3day/cam_audio_test.py) |
| 이재용 · STT | [담당 문서](docs/team/jeayong.md) | [STT 비교/CER](compare_stt.py), [Whisper 파인튜닝](finetune_whisper.py), [Zeroth 전처리](prepare_zeroth.py), [학습 환경 점검](check_train_env.py) |
| 최모세 · 비전 | [담당 문서](docs/team/mosae.md) | [인물 추적](person_tracking.py), [얼굴 크롭](face_crop_function.py), [입술 거리 실험](lip_distance_test.py), [가림 시험](occlusion_test.py), [추적·입술 JSON 출력](tracking_lip_output.py) |
| 이남호 · 융합/UI | [담당 문서](docs/team/namho.md) | [말풍선 데모](speech_bubbles.py), [발화자 매칭](speaker_matching.py), [초기 통합 실행 스크립트](stt_face_tracking.py), [최신 통합 실행 스크립트](stt_face_tracking_latest.py), [실험 노트북](stt_face_tracking.ipynb), [v5 실행 코드](stt_face_tracking_v5.py), [v5 코드 해설 노트북](stt_face_tracking_v5.ipynb) |

### 현재까지 확인한 작업

**음성 인식(STT)**: STT 모듈에는 마이크 레벨 확인, 거리별 녹음, STT 백엔드 비교, 문자 오류율(CER) 평가, 소음 합성, 대화 분할, Whisper 전체 학습/LoRA 학습 및 평가 코드가 있습니다. [Zeroth-Korean 데이터 분할 보고서](data/manifests/zeroth_report.json)의 기록상 train 19,569개(45.4시간), dev 300개(0.72시간), test 457개(1.19시간)입니다. 단, test 문장 457개 중 416개가 train 문장과 일치한다고 기록되어 있으므로, 독립 평가의 근거로는 주의가 필요합니다. 파인튜닝 완료·성능 향상은 별도 로그로 확인해야 합니다.

**융합/UI**: `speech_bubbles.py`는 가상 인물 3명의 한글 말풍선 데모, `speaker_matching.py`는 공통 JSON 메시지의 시간 겹침 기반 화자 매칭입니다. 최신 `stt_face_tracking_latest.py`는 SFace 얼굴 임베딩으로 ID를 추적하고 입술 움직임·음성 에너지의 동기화 근거로 발화 구간당 화자 1명 또는 미확인을 결정합니다. 확정 작업을 우선 처리하고 임시 자막은 최신 작업 1개만 유지합니다. 상세 실행 방법과 기존 버전의 차이는 [융합/UI 담당 문서](docs/team/namho.md#최신-통합-실행)에 정리했습니다.

**비전/Jetson**: 비전 모듈에는 YOLO11·ByteTrack 인물 추적, 얼굴 후보 크롭, 최대 5명의 MediaPipe 랜드마크, 거리별 유지율·FPS 기록, 가림 전후 ID 비교, 입술 좌표/MAR의 JSONL 진단 출력 코드가 있습니다. [전체 프레임·ROI 비교 실험](lip_crop_comparison.py)도 포함됩니다. **`mouth_visible`은 사용자가 지정하는 수동 가림 레이블로 자동 발화 판정 `mouth_moving`과 다릅니다.** 비전 데이터의 `track_id`, `person_xyxy`, 타임스탬프는 공통 JSON 규약으로 변환해야 합니다. Jetson 문서에는 설치 및 동시 구동 테스트 계획과 Docker 예시가 있습니다. 최종 FPS·지연·메모리·화자 인식률은 별도 실측 검증이 필요합니다.

## 최신 통합 실행 스크립트

### v5 코드 해설 노트북

[v5 노트북](stt_face_tracking_v5.ipynb)은 얼굴 ID 추적, 마이크·VAD, 입술·음성 동기화, 화자 판정과 자막 게시를 14개 코드 구간으로 나누어 한국어로 설명합니다. v5의 모델 경로와 실행 조건은 [융합/UI 담당 문서](docs/team/namho.md#v5-코드-해설-노트북)에 정리했습니다.

### Jetson Python 패키지

[`requirement.txt`](requirement.txt)는 Jetson의 Linux ARM64·Python 3.10 환경에서 사용한 패키지 버전 목록입니다. PyTorch, TorchVision, ONNX Runtime GPU는 ARM64 전용 wheel을 사용하며, Ultralytics는 지정된 Git 커밋에서 설치됩니다. Windows나 x86_64 PC에서는 플랫폼에 맞는 패키지 구성이 필요합니다.

Jetson에서 CTranslate2의 `ctranslate2-4.8.5-cp310-cp310-linux_aarch64.whl`을 `/tmp/ct2-wheel/`에 준비한 뒤, Python 3.10 가상환경에서 저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirement.txt
python -m pip check
python stt_face_tracking_latest.py --check-cuda
```

wheel 준비와 CUDA 런타임 구성은 [Jetson Docker 안내](docker/README_v1.6.md)를 참고합니다. 마이크 사용에는 시스템 PortAudio 라이브러리도 필요합니다. 패키지 목록과 함께 카메라 모델, STT 모델 및 실행 스크립트가 요구하는 프로젝트 모듈을 준비해야 합니다.

### 실행 및 출력

[`stt_face_tracking_latest.py`](stt_face_tracking_latest.py)는 마이크 음성을 `faster-whisper`로 인식하고, 웹캠의 입 움직임과 음성을 동기화해 화자를 추정합니다. 웹 화면에 임시·확정 자막을 표시하며, 화자 근거가 부족하면 확정 결과의 `speaker_id`가 `null`일 수 있습니다. `--out`은 확정 결과를 JSONL로 저장합니다.

전체 실행에는 마이크·웹캠, `sounddevice`/PortAudio, `faster-whisper`/CTranslate2와 비전 의존성(OpenCV·MediaPipe·FastAPI·Uvicorn)이 필요합니다. `transcribe_preview`를 제공하는 `stt_vad_stream.py`, `lip_speaker.py`, `publish_partial`을 지원하는 `Vision/face_tracking.py`의 호환 버전을 Python import 경로에 준비해야 합니다. 이 세 모듈은 현재 저장소에 포함되어 있지 않습니다. 오프라인 실행 시 `--model`에 로컬 Whisper 모델 경로를 전달하고, `FACE_MODEL_PATH`에 얼굴 랜드마크 모델 경로, `FACE_REID_MODEL_PATH`에 SFace ONNX 모델 경로를 지정할 수 있습니다. SFace는 최신판의 얼굴 ID 추적에 필수입니다. `main`의 `PROJECT_ROOT`는 실행 파일이 있는 저장소 루트입니다.

```bash
python stt_face_tracking_latest.py --help
python stt_face_tracking_latest.py --check-cuda
python stt_face_tracking_latest.py --list-devices
python stt_face_tracking_latest.py --host 127.0.0.1 --port 8765 --partial-interval 0 --out results.jsonl
```

- STT 기본값은 한국어(`ko`), `cuda`/`float16`, 빔 크기 `1`입니다. 지정 모델이 없으면 로컬 `faster-whisper-small`을 탐색하고, 발견되지 않으면 `small`을 사용합니다. CPU 실행은 `--device cpu --compute-type int8`을 지정합니다.
- 임시 자막은 기본 1.2초 간격으로 갱신을 시도합니다. 위 예시처럼 `--partial-interval 0`을 지정하면 확정 자막만 사용합니다. `--av-offset-ms`는 영상이 오디오보다 늦을 때 양수로 지정합니다.
- JSONL의 `start`·`end`는 세션 기준 초이며 `end_to_publish_s`는 기록된 오디오 구간 끝부터 게시까지의 시간입니다. 브라우저의 실제 표시 시간은 포함하지 않습니다. `--out` 파일은 실행할 때 덮어쓰므로 기록을 보관하려면 다른 파일명을 사용합니다.
- 실제 장비의 정확도·P95 지연·장시간 안정성은 별도 실측이 필요합니다. 장치 분리 후 자동 재연결은 이 실행 파일에 구현되어 있지 않습니다.

### SFace 얼굴 ID 재인식

[최신 통합 스크립트](stt_face_tracking_latest.py#L139)에서 SFace는 얼굴을 비교할 벡터를 만들고, `FaceEmbeddingTracker`는 그 벡터를 바탕으로 `track_id`를 결정합니다.

![1. 검출 · 12초 뒤 다시 나타난 얼굴에서 특징점 다섯 개 검출](docs/images/sface/01-detection.png)

![2. 정렬 · 양쪽 눈, 코, 양쪽 입꼬리로 얼굴 정렬](docs/images/sface/02-alignment.png)

![3. 임베딩 · SFace가 얼굴을 정규화한 특징 벡터로 변환](docs/images/sface/03-embedding.png)

![4. 유사도 비교 · ID 1은 0.88, ID 2는 0.30, 예시 기준선은 0.48](docs/images/sface/04-similarity.png)

!<img width="743" height="220" alt="image" src="https://github.com/user-attachments/assets/4047e0b5-7d49-4327-86ed-668ed671a3d4" />

)

<details>
<summary>처리 흐름과 ID 판정 조건</summary>

**1. 얼굴 검출부터 유사도 계산까지**

```mermaid
flowchart TD
    A["MediaPipe가 카메라 프레임에서 얼굴과 랜드마크 검출"] --> B["양쪽 눈·코·양쪽 입꼬리로 얼굴 정렬 및 크롭"]
    B --> C["SFace가 얼굴 특징 벡터 추출"]
    C --> D["특징 벡터를 길이 1로 정규화"]
    D --> E["세션에 저장된 얼굴 벡터와 코사인 유사도 비교"]
    F["세션 메모리의 ID별 기준 벡터"] --> E
    E --> G["ID별 최고 유사도로 후보 순위 결정"]
```

**2. 기존 ID 복구 또는 새 ID 발급**

```mermaid
flowchart TD
    A["ID별 유사도 순위"] --> B{"최고 점수가 설정된 기준 이상인가?"}
    B -->|예| C{"최고 ID가 이 프레임에서 미사용이고<br/>2위가 없거나 점수 차가 0.07 이상인가?"}
    C -->|예| D["기존 ID 할당 · 화면에서 사라졌던 ID면 복구"]
    C -->|아니요| E["이번 프레임은 ID 보류"]
    B -->|아니요 또는 저장된 ID 없음| F{"1초 이내의 임시 후보와 기준 이상으로 일치하는가?"}
    F -->|다른 프레임에서 일치| G["새 ID 발급 및 기준 벡터 저장"]
    F -->|같은 프레임에서 일치| E
    F -->|일치하는 후보 없음| H["임시 후보 저장 · 다음 프레임 대기"]
```

</details>

예를 들어 같은 세션에서 다시 나타난 얼굴의 유사도가 `ID 1`에 `0.88`, `ID 2`에 `0.30`이고 기준을 `0.48`로 설정했다면, `ID 1`을 아직 다른 얼굴에 할당하지 않은 프레임에서 `ID 1`을 복구합니다. 마지막 관측 기록이 만료된 뒤에도 기준 벡터는 세션 메모리에 남아 재인식에 사용됩니다.

### 인터페이스와 공통 예제

- [공통 JSON 메시지 정의](docs/message_format.md) — `vision.frame`, `stt.segment`, `session_id`, 인물 ID, 음성 구간 및 타임스탬프 등 모듈 간 메시지 규약.
- [6인 예시 JSON](docs/voice_focus_examples.json) — 통합 및 발화자 매칭에 사용하는 예제 메시지.
- [비전 구현·실험 설명](docs/team/mosae.md) — 인물 추적, 입술 랜드마크, 가림 실험, JSONL 진단 데이터와 실행 주의사항.
- [STT 인수인계·실험 자료](docs/team/jeayong.md) — 음성 비교, 학습 관련 스크립트와 데이터.
- [융합 실행 절차](docs/team/namho.md#최신-통합-실행) — 실행 옵션과 환경 의존성 설명.

**메시지 통합 주의:** 공통 메시지 규약의 `person_id`, `start_ms`/ `end_ms`와 통합 실행 스크립트의 `speaker_id`, `start`/ `end`(초 단위)는 그대로 같은 형식이 아닙니다. 최종 통합 전에 ID 의미와 밀리초/초 단위를 명시적으로 매핑해야 합니다. 확정 자막으로 연동할 때는 `--partial-interval 0`을 사용합니다.

### 문서 업데이트 원칙

- 각 담당자는 자기 브랜치에서 소스와 상세 README를 관리합니다.
- `main`의 README에는 공통 일정, 설치 절차와 통합된 기능의 진입점을 기록합니다.
- 새로운 기능을 실제로 실행해 확인한 경우 사용 환경, 실행 명령, 측정 조건 및 결과를 담당 브랜치에 먼저 기록한 뒤 이곳에 요약합니다.
