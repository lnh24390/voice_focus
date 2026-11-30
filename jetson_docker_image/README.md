# Jetson AV — BuildKit 개발 및 라이브러리 검증 환경

## 대상 및 설계

- Jetson ARM64, 호스트 L4T R36.4.7 / JetPack 6.2.1+b38
- 컨테이너 Python 3.10.x (호스트 확인값 3.10.12와 같은 minor 버전)
- 기존 `ultralytics/ultralytics:8.4.220-jetson-jetpack6` 베이스와 PyTorch, Torchvision, CUDA, OpenCV 유지
- MediaPipe 1.2.3 ARM64 Wheel, Face Landmarker FP16 v1 (CPU delegate)
- 카메라, 마이크, GUI, 음성인식 테스트 없음. 정적 샘플 및 합성 텐서만 사용.
- BuildKit pip 캐시를 이미지 외부에 저장. 소스 및 개인 모델, 데이터는 이미지에 복사하지 않음.

## 1. Jetson 터미널에서 압축 해제 후 이동

```bash
unzip jetson-av-buildkit.zip
cd jetson-av-buildkit
```

Docker가 설치되어 있고 NVIDIA 컨테이너 런타임을 사용할 수 있어야 한다. 인터넷은 처음 이미지/패키지/모델을 내려받는 빌드 단계에서 필요하다.

## 2. 사전 진단 (권장)

```bash
bash check-base.sh
```

이미 베이스 이미지가 로컬에 있으면 이를 사용하고, 없으면 다운로드한다. 호스트가 아닌 컨테이너의 Python 버전, 실제 import되는 NumPy 버전과 경로, 중복 NumPy 메타데이터, 보호할 패키지 버전을 출력한다. `[PASS] Base NumPy metadata and matplotlib requirement`가 나오면 진행한다. 실제 NumPy가 1.21.5이고 Matplotlib이 >=1.23을 요구하거나 메타데이터와 import 버전이 다르면 중단한다. 이 경우 출력 전체를 확인한 후 베이스 이미지 문제를 먼저 해결해야 한다. 임의 업그레이드하지 않는다.

## 3. 빌드

```bash
bash build.sh
```

동일 명령을 직접 실행하려면:

```bash
set -o pipefail
sudo env DOCKER_BUILDKIT=1 docker build --platform linux/arm64 --progress=plain -t jetson-av:1.2 . 2>&1 | tee build.log
```

MediaPipe 설치 단계에서 pip cache mount를 사용한다. 기존 의존성 중 만족하는 것은 재사용하고 없는 것만 설치한다. NumPy/PyTorch/OpenCV 등의 버전을 임의로 바꾸지 않는다. 기존 설치 패키지의 제약과 충돌할 경우 오류로 중단한다. 마지막 단계에서는 OpenCV CPU 테스트와 실제 얼굴 이미지에 대한 MediaPipe CPU 추론을 수행한다. `--no-cache`나 `--pull`을 습관적으로 사용하지 않는다. Dockerfile 변경으로 첫 빌드는 기존 캐시를 일부 재사용하지 못할 수 있다. 이후 같은 빌더에서 패키지 다운로드 캐시 및 레이어를 재사용한다. 빌드 로그는 `build.log`에 저장된다.

## 4. 장치 없는 전체 테스트

```bash
bash test.sh
```

직접 실행:

```bash
sudo docker run --rm --runtime=nvidia --network none --entrypoint python3 \
    jetson-av:1.2 /opt/jetson-tests/test_stack.py
```

- `opencv`: 이미지 색상 변환과 PNG 인코딩/디코딩, NumPy/OpenCV 버전 출력
- `torch`: CUDA 행렬 연산, Torchvision CUDA NMS
- `yolo`: 베이스 이미지의 YOLO26n 가중치와 정적 이미지로 FP16 CUDA 추론
- `mediapipe`: Face Landmarker CPU 추론, 478 landmarks, 52 blendshapes, jawOpen

기대 결과: `[PASS] opencv`, `[PASS] torch`, `[PASS] yolo`, `[PASS] mediapipe`, `Summary: 4/4 passed`. 실패하면 종료 코드 1. GPU 테스트는 Jetson NVIDIA 런타임 필요; 웹캠, 마이크, GUI, 런타임 인터넷은 필요 없음. OpenCV 자체의 CUDA 지원 여부는 참고 정보이며 GPU PyTorch 성공과 별개다.

개별 테스트 예시:

```bash
bash test.sh --only torch
bash test.sh --only opencv mediapipe
bash test.sh --only yolo
```

기본 YOLO 가중치가 베이스 이미지의 `/ultralytics/yolo26n.pt`에 없으면 테스트에서 오류로 알려준다. 가지고 있는 가중치를 호스트 `models/yolo26n.pt`에 놓고 다음처럼 지정할 수 있다.

```bash
sudo docker run --rm --runtime=nvidia --network none \
    -v "$PWD/models:/local-models:ro" -e YOLO_MODEL_PATH=/local-models/yolo26n.pt \
    --entrypoint python3 jetson-av:1.2 /opt/jetson-tests/test_stack.py --only yolo
```

## 5. 개발 (코드 변경 시 재빌드 불필요)

```bash
bash dev.sh
```

호스트 프로젝트 폴더를 `/workspace`에 연결한다. `src/`, `tests/`, `models/`, `outputs/`의 변경이 즉시 반영된다. 컨테이너 안에서:

```bash
python3 /workspace/tests/test_stack.py
# 특정 테스트만
python3 /workspace/tests/test_stack.py --only opencv mediapipe
exit
```

개발 컨테이너는 종료 시 삭제되지만 호스트의 `/workspace` 파일은 유지된다. 컨테이너 내부에서 임시 설치한 라이브러리는 유지되지 않는다. 의존성을 영구적으로 변경하려면 Dockerfile/설치 스크립트를 수정하고 `bash build.sh`를 실행한다. 이미지 내장 테스트를 업데이트하려면 재빌드가 필요하지만 마운트된 테스트는 재빌드 없이 실행된다. 내장 모델과 테스트 자산은 `/models`, `/opt/jetson-tests`에 있어 마운트로 가려지지 않는다.

## 6. 용량 확인 및 캐시 관리

```bash
sudo docker image ls
sudo docker system df -v
sudo docker history jetson-av:1.2
```

`.dockerignore`는 Dockerfile, 설치 스크립트 및 테스트 스크립트만 허용한다. 영상·데이터·개인 가중치 등은 Build Context에 들어가지 않는다. 다운로드 캐시는 최종 이미지 밖에 존재하지만 Jetson 디스크는 차지한다. 베이스 이미지의 CUDA/PyTorch 등 기존 레이어는 그대로 남으므로 이 방식으로 그 용량 자체를 줄일 수는 없다. 공통 레이어는 여러 이미지에서 공유된다. `docker builder prune`, `docker system prune -a`는 반복 빌드 캐시를 없앨 수 있으므로 개발 중에는 피한다. 공간이 부족하면 먼저 사용량을 확인하고 필요한 캐시만 선별 관리한다.

## 7. 제한 및 문제 해결

- `tail -n 100 build.log`로 오류를 확인한다. 이전 `numpy==1.21.5` 충돌에 대해서는 Python 우선순위에 맞춘 메타데이터 수집 및 실제 NumPy import 검증, 만족하는 기존 의존성의 재설치 생략을 적용했다. 실제 활성 NumPy가 구버전이라면 자동으로 해결하지 않는다.
- MediaPipe의 OpenCV 배포판 이름 의존성을 기존 `cv2`로 대체했다. `pip check`가 OpenCV 이름 불일치를 보고할 수 있다. 실제 추론 테스트를 기준으로 기능 검증한다.
- `RUN --mount` 관련 오류가 나면 Docker/BuildKit 지원 여부와 `docker buildx version`을 확인한다.
- 베이스 태그와 MediaPipe 버전, 모델 URL을 고정했으나 이미지 digest, 모델 체크섬 및 모든 신규 전이 의존성 버전까지 고정한 것은 아니다.
- 이 프로젝트는 환경 스모크 테스트용이다. 다중 얼굴·발화 정확도·실시간 FPS는 아직 검증하지 않는다.
- 작성 환경에서 Python 문법 및 shell 문법, ZIP 구조를 검사했다. 실제 Jetson에서 Docker 빌드 및 GPU/CPU 모델 추론은 수행하지 않았다.

공식 문서: https://docs.docker.com/build/cache/optimize/ , https://docs.ultralytics.com/guides/docker-quickstart/ , https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python
