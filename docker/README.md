# 오디오·비전 융합 실시간 자막 시스템 — Python 개발 환경

이 문서는 Jetson Orin에서 실행되는 Docker 이미지의 개발 환경을 설명한다. 두 Dockerfile과 MediaPipe·faster-whisper 설치 스크립트를 기준으로 작성했으며, 팀원은 이미지에 구성된 환경을 그대로 사용한다. 팀원은 아래에 명시된 라이브러리, 모델 경로, 장치 접근 방식과 데이터 규약을 참고하여 Python 모듈을 작성한다.

프로젝트 목표는 USB 카메라와 마이크의 데이터를 바탕으로 발화 내용을 문자로 변환하고, 발화자를 식별하여 해당 인물 옆에 자막을 표시하는 것이다. Docker 이미지는 이를 위한 개발 환경이며, 화자 분리·오디오/비전 융합·실시간 자막 기능 자체가 구현되어 있는 것은 아니다.

## 1\. Docker 이미지 구성

| 구분 | `Dockerfile_v1.5` | `Dockerfile_v1.5.faster-whisper` |
| :---- | :---- | :---- |
| 역할 | 공통 오디오·비전 기반 이미지 | 기반 이미지에 STT 환경 추가 |
| 기본 이미지 | `ultralytics/ultralytics:8.4.220-jetson-jetpack6` | `jetson-av:1.5-base` |
| 주요 추가 구성 | MediaPipe, LAP, FastAPI, Uvicorn, 모델 가중치 | CTranslate2, faster-whisper |
| 작업 디렉터리 | `/workspace` | `/workspace` (지정된 기반 이미지에서 상속하는 구성) |

두 번째 Dockerfile은 `jetson-av:1.5-base`에 첫 번째 Dockerfile의 환경이 포함되어 있다는 전제로 작성되었다. 실제 기반 이미지 태그 및 Docker Hub의 최종 이미지 이름은 팀에서 공유한 값을 사용한다. 두 환경이 모두 필요한 경우 faster-whisper가 추가된 최종 이미지를 사용한다.

### 하드웨어 및 실행 환경

| 항목 | 설정 |
| :---- | :---- |
| 대상 장치 | NVIDIA Jetson Orin (프로젝트 장치: Orin Nano) |
| JetPack | 6.2.3 |
| L4T | R36.5.2 (Dockerfile에 명시된 대상) |
| CPU 아키텍처 | ARM64 (`aarch64`) |
| Python | 3.10.x (두 설치 스크립트 및 STT 빌더에서 요구) |
| CUDA | 12.6 (CTranslate2 빌드 기준) |
| cuDNN | 9.3.0 |
| GPU Compute Capability | 8.7 (`sm_87`, CTranslate2 컴파일 대상) |

2\. Python 라이브러리 및 담당 기능

| 라이브러리 | import | 버전 / 설치 상태 | 용도 |
| :---- | :---- | :---- | :---- |
| PyTorch | `torch` | 기반 이미지에서 상속, 정확한 버전 미기재 | GPU 텐서 연산, 딥러닝 추론 |
| TorchVision | `torchvision` | 기반 이미지에서 상속·버전 보호, 정확한 버전 미기재 | 영상 전처리, PyTorch 비전 기능 |
| OpenCV | `cv2` | 기반 이미지의 `cv2` 재사용, 정확한 버전 미기재 | 웹캠 입력, 프레임 가공, 영상 렌더링 |
| Ultralytics | `ultralytics` | 기반 이미지 태그 `8.4.220` (실제 패키지 버전은 미확인) | YOLO 객체 검출 및 추적 |
| MediaPipe | `mediapipe` | `1.2.3` (기본 빌드 인자, 설치 후 버전 확인) | 얼굴 랜드마크 및 입술 좌표 추출 |
| LAP | `lap` | `0.5.12` | ByteTrack 등의 데이터 연관 연산 |
| FastAPI | `fastapi` | 버전 미고정 | 웹 API, 스트리밍 엔드포인트 |
| Uvicorn | `uvicorn` | 버전 미고정 | ASGI 서버 |
| faster-whisper | `faster_whisper` | `1.2.1` (최종 이미지의 기본 빌드 인자, 설치 후 버전 확인) | Whisper 기반 음성 인식(STT) |
| CTranslate2 | `ctranslate2` | `4.8.5` (최종 이미지, 자체 CUDA/cuDNN wheel 빌드 및 버전 확인) | CUDA/cuDNN 기반 STT 추론 엔진 |
| NumPy | `numpy` | 기반 버전·활성 import 경로 보호, 정확한 버전 미기재 | 영상·음성 배열 처리 |
| PyAV | `av` | `av<19` 및 faster-whisper 의존성 조건, 정확한 버전 미기재 | 오디오 파일 디코딩 |
| ONNX Runtime | `onnxruntime` | 기반 `onnxruntime-gpu`가 있으면 조건부 재사용, 정확한 버전 미기재 | ONNX 모델 추론, faster-whisper VAD 관련 기능 |
| Matplotlib | `matplotlib` | 기반 설치 시 버전 보호 및 NumPy 요구사항 확인 | 분석 그래프, 시각화 |
| TensorRT | `tensorrt` | 기반 설치 시 버전 보호, 정확한 버전 미기재 | TensorRT 추론 (별도 모델 변환·설정 필요) |
| packaging | `packaging` | 설치 스크립트에서 사용하는 기존 의존성, 버전 미기재 | 패키지 버전·요구사항 해석 |

**표의 해석:** 명시된 버전은 기본 빌드 인자 또는 설치 제약이다. 기반 이미지의 패키지와 동적으로 해석되는 전이 의존성의 실제 설치 버전은 네 파일만으로 확정할 수 없다. 보호 대상이라는 사실만으로 해당 패키지의 설치가 보장되는 것은 아니다.

**오디오 입력 관련 주의:** `libportaudio2`는 첫 번째 Dockerfile에서 설치하는 시스템 라이브러리다. Python 바인딩인 `sounddevice`, `PyAudio`의 설치 여부는 Dockerfile만으로 확인할 수 없다. 마이크 입력 모듈 작성 전에 팀에서 실제 이미지의 패키지 구성을 공유하고, 필요한 바인딩을 확정한다.

`pyannote.audio`, SpeechBrain, TalkNet, Light-ASD 등의 화자 분리/능동 화자 탐지 모델은 두 Dockerfile에 명시적으로 설치되지 않는다. YOLO 추적 및 MediaPipe 입술 움직임만으로 음성 화자 분리가 자동으로 이루어지는 것도 아니다.

### 2.1 MediaPipe 설치 정책 (`scripts/install_mediapipe.py`)

- ARM64 (`aarch64`) 및 Python 3.10.x를 요구한다. 기본 Dockerfile은 MediaPipe `1.2.3`을 인자로 전달한다.  
- 기존 배포 패키지 목록을 수집하고 유효한 버전을 constraints로 고정한다(MediaPipe 자체 제외). MediaPipe는 `--no-deps --only-binary=:all:`로 설치하고, 설치된 패키지의 메타데이터에서 필요한 의존성을 읽는다.  
- 이미 설치된 의존성은 요구 버전과 호환되는 경우 재사용한다. 누락된 의존성만 wheel로 설치하며, 기존 버전과 충돌하면 자동 업그레이드하지 않고 오류를 발생시킨다.  
- `opencv-`로 시작하는 MediaPipe 의존성은 별도로 설치하지 않고 기반 이미지의 `cv2`를 재사용한다. `opencv-contrib-python`이나 `opencv-python-headless`를 추가 설치할 필요가 있다고 임의 판단하지 않는다.  
- 활성 NumPy의 버전 및 파일 경로를 새 Python 프로세스에서 확인하고, 패키지 메타데이터와 일치하는지 및 기존 Matplotlib의 NumPy 요구사항을 충족하는지 확인한다. 설치 전후 NumPy 버전과 경로가 바뀌면 오류가 발생한다.  
- 명시적으로 보호하는 패키지: `numpy`, `torch`, `torchvision`, `ultralytics`, `onnxruntime-gpu`, `tensorrt`, `matplotlib`, `opencv-python`, `opencv-python-headless`, `opencv-contrib-python`, `opencv-contrib-python-headless`.  
- `--check-base`는 기반 NumPy와 Matplotlib 호환성 등을 확인하는 읽기 전용 분기다. 팀원이 애플리케이션을 실행할 때 호출하는 API가 아니다.

### 2.2 faster-whisper 설치 정책 (`scripts/install_faster_whisper.py`)

- ARM64 및 Python 3.10.x를 요구한다. 기본 Dockerfile의 설치 대상은 faster-whisper `1.2.1`, CTranslate2 `4.8.5`이다.  
- Docker 빌더에서 CUDA 12.6, cuDNN 활성화, Orin GPU 아키텍처 `sm_87`을 대상으로 CTranslate2를 컴파일한다. 최종 이미지에서는 `/tmp/ct2-wheel`에 빌드 단계에서 전달한 wheel 정확히 하나를 사용하고, 런타임 공유 라이브러리는 `/opt/ctranslate2` 아래에 둔다.  
- 기존 CTranslate2가 있으면 제거하고 자체 빌드 wheel로 교체한다. 나머지 기존 배포 패키지는 constraints로 고정하며, 설치 후 기존 버전이 변경되면 오류를 발생시킨다.  
- faster-whisper는 `--no-deps`로 먼저 설치한 후 패키지 메타데이터에서 의존성을 읽는다. CTranslate2 요구 버전과 자체 빌드 버전이 호환되는지 확인한다.  
- 기반 이미지에 `onnxruntime-gpu`만 있고 그 버전이 faster-whisper의 `onnxruntime` 요구사항을 충족하면 기존 GPU 배포판을 재사용한다. 두 배포판이 동시에 설치되어 있거나 GPU 배포판 버전이 호환되지 않으면 오류를 발생시킨다. GPU 배포판이 없는 경우에는 일반 `onnxruntime` 의존성 설치 경로를 따른다.  
- `av<19`를 명시한다. 설치 스크립트의 주석에 따르면 PyAV 19에서 제거된 인자를 faster-whisper 1.2.1이 사용하기 때문이다. `av`를 임의로 최신 버전으로 업그레이드하지 않는다.  
- 설치 스크립트는 `numpy`, `torch`, `torchvision`, `cv2`, `mediapipe`, `onnxruntime`, `av`, `ctranslate2`, `WhisperModel` import 및 ONNX Runtime `CPUExecutionProvider`의 존재를 확인하도록 작성되어 있다. 이는 실제 CUDA 추론·VAD 성능·마이크 입력·모델 다운로드의 성공을 보증하는 검사는 아니다.

### 2.3 팀원용 의존성 관리 원칙

위 두 파일은 **이미지 빌드 전용 설치 스크립트**다. Docker Hub에서 완성 이미지를 내려받는 팀원은 Python 애플리케이션 코드에서 해당 스크립트를 import하거나 다시 실행하지 않는다. 특히 CTranslate2 wheel은 빌드 단계의 임시 마운트로 전달되므로 실행 중인 컨테이너에서 같은 설치 스크립트를 그대로 실행하는 방식은 전제하지 않는다.

`onnxruntime-gpu`의 Python import 이름은 `onnxruntime`이고, OpenCV는 `cv2`, PyAV는 `av`, faster-whisper는 `faster_whisper`이다. 배포 패키지 이름과 import 이름을 구분한다. 의존성 검사에서 대체 배포판(OpenCV, ONNX Runtime) 관련 경고가 발생하더라도 무조건 추가 설치하지 말고 팀의 이미지 관리 담당자와 확인한다.

설치 스크립트가 동적으로 읽는 의존성 목록 및 최종 설치 로그는 제공되지 않았다. 따라서 추가 전이 의존성의 정확한 목록·버전은 추정해서 확정하지 않는다.

## 3\. 환경 변수와 모델 경로

Python 코드에서 모델 및 장치 경로를 하드코딩하기보다 `os.getenv()`로 읽는다.

| 환경 변수 | 기본값 | 설명 |
| :---- | :---- | :---- |
| `CAMERA_DEVICE` | `/dev/video0` | USB 웹캠 장치 |
| `YOLO_MODEL_PATH` | `/models/yolo26n.pt` | YOLO26n 가중치 |
| `FACE_MODEL_PATH` | `/models/face_landmarker.task` | MediaPipe Face Landmarker 가중치 |
| `HF_HOME` | `/workspace/models/hf` | Hugging Face 캐시 루트 (최종 STT 이미지) |
| `YOLO_AUTOINSTALL` | `false` | Ultralytics 자동 의존성 설치 비활성화 설정 |
| `PYTHONUNBUFFERED` | `1` | Python 출력 버퍼링 비활성화 |
| `PYTHONDONTWRITEBYTECODE` | `1` | `.pyc` 파일 생성 비활성화 |
| `PIP_NO_CACHE_DIR` | `1` | 일반 pip 캐시 비활성화 |

### 모델 가중치

| 모델 | 이미지에 포함하도록 정의됨 | 사용 방법 |
| :---- | :---- | :---- |
| YOLO26n | 예 | `/models/yolo26n.pt` 로드 |
| MediaPipe Face Landmarker (float16, 모델 리비전 1\) | 예 | `/models/face_landmarker.task` 로드 |
| faster-whisper | 아니요 | 모델 ID로 최초 다운로드 또는 다운로드된 로컬 모델 디렉터리 지정 |

`HF_HOME`은 Whisper 전용 모델 디렉터리가 아니라 Hugging Face 캐시의 루트다. 기본 설정에서는 모델 캐시가 `/workspace/models/hf/hub/` 아래에 관리된다. 최초 모델 다운로드에는 네트워크 연결이 필요하며, 동일한 캐시를 호스트에 유지하면 컨테이너를 재생성해도 모델을 재사용할 수 있다.

## 4\. 개발 환경 실행

이미 Docker Hub에 업로드된 최종 이미지가 있다는 전제다. 별도의 Docker 빌드 절차는 필요하지 않다.

Jetson 호스트의 프로젝트 디렉터리에서 아래 명령을 실행한다. `DOCKER_IMAGE`는 실제 공유된 Docker Hub 이미지명과 태그로 변경한다.

```sh
DOCKER_IMAGE='<DockerHub계정>/<이미지명>:<태그>'

docker pull "$DOCKER_IMAGE"

docker run --rm -it \
  --name jetson-av-dev \
  --runtime nvidia \
  --device /dev/video0:/dev/video0 \
  --device /dev/snd:/dev/snd \
  --mount "type=bind,source=$PWD,target=/workspace" \
  -p 8000:8000 \
  "$DOCKER_IMAGE"
```

- 명령은 호스트에 NVIDIA Container Runtime이 설정되어 있다는 전제다.  
- `/dev/video0`: 카메라 장치. 실제 장치 번호가 다르면 전달 경로와 `CAMERA_DEVICE`를 함께 변경한다.  
- `/dev/snd`: ALSA 오디오 장치 접근. 마이크의 장치 선택은 Python 오디오 라이브러리 설정에서 처리한다.  
- `/workspace`: 호스트 프로젝트 폴더와 연결된다. Python 코드, 로그, 결과 파일 및 HF 캐시를 호스트에 유지한다.  
- `/models`: 이미지 내장 모델 경로다. `/workspace/models`와 다르므로 이 경로 전체를 호스트 폴더로 덮어 마운트하지 않는다.  
- `-p 8000:8000`: FastAPI 등 웹 서버용 예시 포트다. 웹 UI를 개발하지 않는다면 생략해도 된다. 외부 접근이 불필요하면 `-p 127.0.0.1:8000:8000`으로 제한한다.  
- 기본 실행 방식은 Bash 셸이다. 컨테이너 내부에서 `python3`로 각 모듈을 실행한다.

## 5\. 권장 프로젝트 폴더 구조

아래는 팀 협업을 위한 제안 구조이며, Dockerfile에 의해 자동 생성되는 구조는 아니다.

```
project/
├── README.md
├── Dockerfile_v1(2).5
├── Dockerfile_v1.5(2).faster-whisper
├── scripts/                  # 이미지 빌드 전용 (애플리케이션에서 import하지 않음)
│   ├── install_mediapipe.py
│   └── install_faster_whisper.py
├── src/
│   ├── main.py                # 전체 파이프라인 실행
│   ├── config.py              # 환경 변수, 공통 설정
│   ├── capture/
│   │   ├── camera.py          # 카메라 프레임 수집
│   │   └── microphone.py      # 마이크 PCM 수집
│   ├── vision/
│   │   ├── tracking.py        # YOLO 인물 검출·추적
│   │   └── face.py            # 얼굴 랜드마크, 입술 움직임
│   ├── audio/
│   │   ├── stt.py             # faster-whisper 음성 인식
│   │   └── speaker.py         # 음성 화자 분리 (별도 구현 필요)
│   ├── fusion/
│   │   └── matcher.py         # 음성·영상 결과 시간 매칭
│   └── output/
│       ├── renderer.py        # 화자 위치 기반 자막 표시
│       └── server.py          # FastAPI, 웹 스트리밍
├── models/
│   └── hf/                    # HF_HOME: 모델 캐시 (호스트 유지)
├── data/                     # 입력 데이터
├── outputs/                  # 자막·영상·로그 결과
└── .gitignore
```

`models/hf/`, 원본 녹음·영상, 생성 결과물 등은 일반적으로 Git에서 제외한다. 얼굴·음성 데이터는 동의와 보관 정책에 따라 관리한다. Python 모듈은 `src` 아래에 작성하고 필요하면 각 패키지에 `__init__.py`를 둔다. 업로드된 설치 스크립트 파일명은 `install_mediapipe(5).py`, `install_faster_whisper(2).py`이지만, 위 구조는 Dockerfile의 빌드 컨텍스트에서 참조하는 원래 파일명을 사용한다.

## 6\. Python 코드 작성 참고

아래 코드는 각 팀원이 사용할 초기 API 예시다. 완성된 실시간 파이프라인이나 검증 스크립트가 아니며, 실제 이미지에서 실행한 결과가 아니다.

### 6.1 공통 설정 (`src/config.py`)

```py
import os

CAMERA_DEVICE = os.getenv("CAMERA_DEVICE", "/dev/video0")
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "/models/yolo26n.pt")
FACE_MODEL_PATH = os.getenv("FACE_MODEL_PATH", "/models/face_landmarker.task")
HF_HOME = os.getenv("HF_HOME", "/workspace/models/hf")

# 아래 값은 개발 초기 제안값이며 Dockerfile 설정이 아니다.
AUDIO_SAMPLE_RATE = 16_000
AUDIO_CHANNELS = 1
```

### 6.2 카메라 입력 — OpenCV

```py
import cv2
from src.config import CAMERA_DEVICE

cap = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # frame: NumPy 배열, (height, width, 3), BGR, uint8
        # TODO: 프레임 타임스탬프 기록 및 비전 모듈 전달
finally:
    cap.release()
```

OpenCV의 기본 컬러 순서는 BGR이다. MediaPipe에 전달할 때는 RGB로 변환한다. 해상도 및 FPS는 Dockerfile에서 지정하지 않으므로 장치 성능과 처리 속도에 맞추어 팀에서 확정한다.

### 6.3 인물 검출·추적 — YOLO26n / ByteTrack

```py
from ultralytics import YOLO
from src.config import YOLO_MODEL_PATH

model = YOLO(YOLO_MODEL_PATH)


def track_people(frame):
    return model.track(
        source=frame,
        classes=[0],          # COCO person 클래스
        tracker="bytetrack.yaml",
        persist=True,         # 연속 프레임 사이의 추적 상태 유지
        device=0,
        verbose=False,
    )[0]
```

`result.boxes.xyxy`는 픽셀 단위 바운딩 박스, `result.boxes.id`는 추적 ID를 제공한다(추적 ID가 없으면 `None`일 수 있음). `track_id`는 영상 내 추적 식별자이며 실제 이름이나 음성 화자 ID와 동일하지 않다. 동일 스트림에서 모델 인스턴스를 재사용한다.

### 6.4 얼굴 랜드마크 — MediaPipe

```py
import cv2
import mediapipe as mp
from src.config import FACE_MODEL_PATH

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=5,              # 초기 개발 제안값
)

# 한 세션 동안 재사용하고 종료 시 close() 호출
landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)


def detect_faces(frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(image, int(timestamp_ms))
```

`result.face_landmarks`를 통해 얼굴별 정규화 좌표를 얻는다. `VIDEO` 모드의 타임스탬프는 밀리초 단위이며 호출마다 증가해야 한다. 여러 얼굴의 결과 순서가 고정된 인물 ID를 의미하지는 않는다. 얼굴과 YOLO 인물 박스를 연결하고 프레임 간 입술 움직임을 분석하는 로직은 별도로 작성한다. MediaPipe GPU delegate는 이 Dockerfile에서 보장하지 않으므로 예시에서는 기본 실행 설정을 사용한다. 기반 `cv2`를 재사용하는 환경이므로 별도의 OpenCV wheel을 설치하지 않는다.

### 6.5 마이크 입력 및 음성 데이터 규격

Python 오디오 입력 바인딩은 확정되지 않았으므로 특정 라이브러리에 종속된 캡처 코드를 여기서 강제하지 않는다. 마이크 담당자는 실제 설치된 바인딩에 맞추어 다음 규격으로 데이터를 전달한다.

- STT 입력: 16 kHz, mono, `float32` NumPy 배열 (`shape=(samples,)`, 일반적으로 \-1.0\~1.0 범위).  
- 원본 장치가 다른 샘플레이트 또는 채널 수를 사용하면 STT 입력 전에 리샘플링/채널 변환을 수행한다. 실제 마이크 설정을 무조건 16 kHz로 강제하지 않는다.  
- 다채널 마이크를 이용한 방향 추정이 필요하면 원본 다채널 PCM을 별도 유지한다. STT용 mono 변환 데이터로 방향 추정을 대체하지 않는다.  
- 마이크 콜백에서 모델 추론을 직접 수행하지 말고 큐로 데이터를 전달한다.

### 6.6 음성 인식 — faster-whisper

이 모듈은 최종 STT 이미지에서 개발한다. `WhisperModel`의 CUDA 추론 엔진은 PyTorch가 아닌 자체 빌드된 CTranslate2이며, PyAV는 `av<19` 제약을 유지한다. `vad_filter=True` 예시는 기존 ONNX Runtime을 사용하는 구성으로, 설치 스크립트의 CPU provider 확인이 CUDA provider의 존재나 실제 VAD 동작을 증명하지는 않는다.

```py
from faster_whisper import WhisperModel

# small은 초기 개발 예시이며 프로젝트 확정 모델이 아니다.
model = WhisperModel("small", device="cuda", compute_type="float16")


def transcribe_audio(audio):
    # audio: 16 kHz, mono, float32 NumPy 배열
    segments, info = model.transcribe(
        audio,
        language="ko",
        beam_size=1,
        vad_filter=True,
    )
    return [
        {"start_s": s.start, "end_s": s.end, "text": s.text.strip()}
        for s in segments
    ]
```

- 모델은 최초 한 번 로드하고 이후 재사용한다. PyTorch의 `.to("cuda")`가 아니라 CTranslate2의 `device`와 `compute_type` 설정을 사용한다.  
- `segments`는 지연 평가되는 iterable이므로 실제 결과가 필요한 시점에 순회해야 한다.  
- `start_s`, `end_s`는 전달한 오디오 구간 시작점 기준 초 단위다. 세션 시간으로 변환해서 비전 결과와 매칭한다.  
- faster-whisper의 `transcribe()`는 그 자체로 마이크 실시간 스트리밍 또는 화자 분리 API가 아니다. 오디오 청크 구성, 중첩 구간 처리, 결과 중복 제거 및 화자 ID 매칭은 별도 구현한다.  
- `small`, `float16`, `beam_size=1`, `vad_filter=True`는 시작 설정이다. 실제 GPU 메모리·정확도·지연을 기준으로 모델 크기 및 연산 설정을 조정한다.  
- 로컬 가중치를 사용하려면 모델 ID 대신 CTranslate2 형식으로 저장된 모델 디렉터리 경로를 전달한다. 일반 PyTorch Whisper 체크포인트 파일을 그대로 사용할 수는 없다.

### 6.7 출력 및 웹 서버

FastAPI와 Uvicorn은 웹 서버 구성에 사용할 수 있다. `src/output/server.py`에 FastAPI 객체 `app`을 정의한 경우 `/workspace`에서 다음과 같이 실행한다.

```sh
python3 -m uvicorn src.output.server:app --host 0.0.0.0 --port 8000
```

영상은 OpenCV로 말풍선을 합성한 후 MJPEG 등으로 전달할 수 있으며, 자막 이벤트는 WebSocket으로 전송하는 구성을 고려한다. 브라우저에서 한국어 자막을 렌더링하는 방법을 권장한다. `cv2.putText()`의 기본 Hershey 폰트는 한글 렌더링에 적합하지 않다. Dockerfile은 GUI 디스플레이 전달이나 한글 폰트를 명시적으로 설정하지 않는다.

## 7\. 팀 공통 데이터 규약 (제안)

### 타임스탬프 동기화

오디오와 영상의 처리 완료 시간이 아닌 **입력 획득 시간**을 기준으로 융합한다. 메인 프로세스에서 세션 시작점을 한 번 생성하고 모든 수집 모듈이 공유한다.

```py
import time

session_start_ns = time.monotonic_ns()


def session_ms(capture_ns):
    return (capture_ns - session_start_ns) / 1_000_000
```

카메라는 `cap.read()` 직후의 monotonic 시간을 획득 시각의 근사값으로 사용할 수 있다. 오디오는 가능하면 장치의 ADC 시간 정보를 세션 시계로 변환하거나, 버퍼 샘플 수와 샘플레이트를 기준으로 청크 시작 시간을 추정한다. 콜백 도착 시각은 첫 샘플의 실제 획득 시간과 다를 수 있다. 장치 버퍼링, 지연 및 시계 드리프트는 추후 보정한다.

STT 세그먼트의 시간을 연속된 오디오 청크의 세션 시작 시간에 더한다.

```py
segment_start_ms = chunk_start_ms + segment_start_s * 1000
segment_end_ms = chunk_start_ms + segment_end_s * 1000
```

### 모듈 간 데이터 인터페이스

다음 필드명과 단위는 협업을 위한 제안이며, 구현 시작 전에 팀 내에서 합의한다. 영상과 PCM 배열은 내부 객체로 전달하고, JSON/WebSocket 메시지에는 필요한 메타데이터와 자막만 포함한다.

| 모듈 | 주요 전달 필드 | 설명 |
| :---- | :---- | :---- |
| 카메라 | `frame_id`, `timestamp_ms`, `frame` | BGR 영상 프레임과 획득 시간 |
| 마이크 | `start_ms`, `end_ms`, `sample_rate`, `audio` | 음성 청크 및 세션 시간 구간 |
| 인물 추적 | `timestamp_ms`, `track_id`, `bbox_xyxy` | 영상 내 인물 ID, 픽셀 단위 좌표 |
| 입술 움직임 | `timestamp_ms`, `track_id`, `mouth_score` | 인물별 발화 후보 점수 (0\~1로 정규화하는 방안) |
| STT | `start_ms`, `end_ms`, `text` | 변환된 텍스트와 세션 기준 구간 |
| 화자 분리 | `start_ms`, `end_ms`, `speaker_id` | 음성 기반 화자 식별 결과 (미구현) |
| 융합 | `start_ms`, `end_ms`, `speaker_id`, `track_id`, `text`, `confidence`, `status` | 화자·영상 위치 연결 결과 |

융합 출력 예시 (설명용 임의 값):

```json
{
  "start_ms": 1250.0,
  "end_ms": 3100.0,
  "speaker_id": "S1",
  "track_id": 3,
  "text": "안녕하세요.",
  "confidence": 0.85,
  "status": "confirmed"
}
```

`track_id` 또는 `speaker_id`가 아직 결정되지 않았으면 `null`, `status`는 `unconfirmed`를 사용한다. `confidence` 산정 방법과 확정 임계값은 융합 모듈에서 정한다. 위의 0.85는 실측 성능 또는 임계값이 아니다.

## 8\. 개발 시 주의사항

- 기반 이미지의 CUDA/PyTorch/OpenCV 조합을 유지한다. 무분별한 `pip install -U` 또는 시스템 CUDA 재설치는 의존성 충돌을 유발할 수 있다. 새로운 패키지는 팀과 협의한다.  
- `numpy`, `torch`, `torchvision`, `opencv-*`, `onnxruntime`, `onnxruntime-gpu`, `ctranslate2`, `av`를 개별적으로 추가 설치하거나 교체하지 않는다. 특히 NumPy는 apt/pip 배포판이 공존할 수 있으므로 실제 import 경로가 중요하다.  
- 패키지 요구 버전 충돌이 생기면 애플리케이션 실행 중 자동 설치하도록 구현하지 않는다. 공통 이미지의 의존성 정책에 맞춰 이미지 관리 담당자가 해결한다. 설치 스크립트의 기존 검사는 빌드 과정에 포함되어 있지만, 이 README는 별도의 설치·검증 스크립트를 제공하지 않는다.  
- GPU 가속은 라이브러리마다 다르다. PyTorch 기반 YOLO와 CTranslate2 기반 faster-whisper는 서로 다른 추론 엔진을 사용하며, MediaPipe/OpenCV의 GPU 가속까지 자동 보장되는 것은 아니다.  
- Jetson의 CPU/GPU 메모리는 제한적이다. 각 모델은 한 번만 초기화하고, 큐 크기와 프레임 처리 주기를 제한한다. 오래된 영상 프레임 폐기 등 과부하 정책은 모듈별로 합의한다.  
- 카메라·오디오 수집, 비전 추론, STT, 융합 및 출력은 독립적으로 처리할 수 있도록 설계한다. 수집 루프에서 장시간 추론을 실행하지 않는다.  
- 스크립트는 `/workspace` 기준 경로를 사용한다. 호스트 전용 절대 경로를 코드에 포함하지 않는다.  
- 설치 버전 변경, 모델 경로 변경, 모듈 인터페이스 변경이 발생하면 README도 함께 수정한다.

## 9\. 팀 내 확정이 필요한 사항

| 항목 | 현재 상태 |
| :---- | :---- |
| Docker Hub 최종 이미지명/태그 | 제공되지 않음 |
| 실제 설치 패키지와 버전 | 네 소스에서 지정한 버전 및 제약은 반영 완료; 기반 패키지·전이 의존성의 실설치 목록과 버전은 미확인 |
| GPU 추론 및 ONNX Runtime CUDA provider | CTranslate2 CUDA 빌드 구성은 확인; 실제 런타임 동작 및 ORT CUDA provider는 미확인 |
| 마이크 Python 라이브러리 및 장치 인덱스 | 미확정 |
| 카메라 해상도·FPS | 미확정 |
| Whisper 모델 크기·연산 정밀도·청크 길이 | 초기 예시만 제시 |
| 음성 화자 분리 및 능동 화자 탐지 알고리즘 | 별도 선정·구현 필요 |
| 음성/영상 동기화 오차 및 융합 정책 | 개발 및 실측 필요 |
| 웹 UI 및 한글 폰트 구성 | 구현 방식 미확정 |

## 10\. 참고 자료

- `Dockerfile_v1(2).5` — 공통 AV 이미지 구성 및 모델 경로의 근거  
- `Dockerfile_v1.5(2).faster-whisper` — STT 이미지 구성 및 CTranslate2 빌드 설정의 근거  
- `install_mediapipe(5).py` (Dockerfile에서는 `scripts/install_mediapipe.py`) — MediaPipe 설치, 기반 패키지 보호 및 NumPy 경로 정책의 근거  
- `install_faster_whisper(2).py` (Dockerfile에서는 `scripts/install_faster_whisper.py`) — CTranslate2 wheel, ONNX Runtime 재사용, PyAV 제약 및 기존 버전 보호의 근거  
- `오디오·비전 융합 실시간 자막 시스템 기획서_이재용.docx` — 시스템 처리 흐름 및 기능 목표 (3\~4페이지)  
- `프로젝트-개요.txt` — 프로젝트 범위

이 README는 제공된 두 Dockerfile, 두 패키지 설치 스크립트 및 프로젝트 자료를 바탕으로 작성한 개발 가이드다. 빌드 인자 기본값과 설치 정책을 정리했으며 Docker Hub 이미지의 실제 설치 결과는 확인하지 않았다. 예시 코드의 Jetson 실행, 패키지 호환성 및 GPU 추론 검증은 수행하지 않았다. 폴더 구조, 데이터 규격, STT 모델 및 실행 파라미터는 기존 개발 제안으로 유지했다.
