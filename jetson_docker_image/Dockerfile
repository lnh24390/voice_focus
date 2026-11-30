# syntax=docker/dockerfile:1
# Jetson Orin: L4T R36.4.7 / JetPack 6.2.1+b38 / ARM64
ARG BASE_IMAGE=ultralytics/ultralytics:8.4.220-jetson-jetpack6
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_AUTOINSTALL=false \
    FACE_MODEL_PATH=/models/face_landmarker.task \
    TEST_FACE_IMAGE=/opt/jetson-tests/assets/business-person.png \
    YOLO_MODEL_PATH=/ultralytics/yolo26n.pt
ARG MEDIAPIPE_VERSION=1.2.3
WORKDIR /workspace

# Keep the base CUDA/PyTorch/OpenCV stack; install only native runtime dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libportaudio2 libgl1 libegl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models /opt/jetson-tests/assets

# pip cache is stored by BuildKit, not in the image. A failed install can reuse it.
RUN --mount=type=bind,source=scripts/install_mediapipe.py,target=/tmp/install_mediapipe.py,readonly \
    --mount=type=cache,id=jetson-av-pip-arm64-py310,target=/root/.cache/pip,sharing=locked \
    env -u PIP_NO_CACHE_DIR PIP_CACHE_DIR=/root/.cache/pip \
    python3 /tmp/install_mediapipe.py "${MEDIAPIPE_VERSION}"

# Small, fixed-version model and static test input; no camera or microphone.
ADD https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task /models/face_landmarker.task
ADD https://storage.googleapis.com/mediapipe-assets/business-person.png /opt/jetson-tests/assets/business-person.png
RUN chmod 644 /models/face_landmarker.task /opt/jetson-tests/assets/business-person.png

# Keep tests outside /workspace; bind mounting source won't hide them.
COPY tests/test_stack.py /opt/jetson-tests/test_stack.py
RUN python3 /opt/jetson-tests/test_stack.py --only opencv mediapipe

# Source, local weights, outputs and datasets remain on the host.
ENTRYPOINT []
CMD ["/bin/bash"]
