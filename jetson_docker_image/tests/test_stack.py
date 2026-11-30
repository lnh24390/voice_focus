"""Hardware-independent input smoke tests (GPU required for torch and YOLO). No camera or microphone. Exit 1 on failure."""
import argparse
import os
import platform
import sys
import time
import traceback
from pathlib import Path


def test_opencv():
    import cv2
    import numpy as np
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    ok, encoded = cv2.imencode('.png', rgb)
    assert ok and cv2.imdecode(encoded, cv2.IMREAD_COLOR).shape == image.shape
    print(f'OpenCV={cv2.__version__}, NumPy={np.__version__}, cv2={cv2.__file__}')
    try:
        count = cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, 'cuda') else 0
        print('OpenCV CUDA devices (informational):', count)
    except cv2.error as exc:
        print('OpenCV CUDA query unavailable (informational):', exc)


def test_torch():
    import torch
    import torchvision
    print(f'PyTorch={torch.__version__}, Torchvision={torchvision.__version__}, CUDA={torch.version.cuda}')
    assert torch.cuda.is_available(), 'CUDA unavailable: use --runtime=nvidia on Jetson'
    print('GPU:', torch.cuda.get_device_name(0))
    x = torch.eye(32, device='cuda')
    assert torch.allclose(x @ x, x)
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device='cuda')
    scores = torch.tensor([0.9, 0.8], device='cuda')
    keep = torchvision.ops.nms(boxes, scores, 0.5)
    assert keep.is_cuda and keep.tolist() == [0], 'Torchvision CUDA NMS failed'
    torch.cuda.synchronize()


def test_yolo():
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    weights = Path(os.environ.get('YOLO_MODEL_PATH', '/ultralytics/yolo26n.pt'))
    assert weights.is_file(), f'Missing YOLO weights: {weights}'
    image = cv2.imread(os.environ.get('TEST_FACE_IMAGE', '/opt/jetson-tests/assets/business-person.png'))
    assert image is not None, 'Missing test image'
    model = YOLO(str(weights))
    results = model.predict(image, device=0, imgsz=640, half=True, verbose=False)
    torch.cuda.synchronize()
    assert len(results) == 1 and next(model.model.parameters()).is_cuda
    print(f'Ultralytics={ultralytics.__version__}, model={weights.name}, speed={results[0].speed}')
    print('Detected objects:', len(results[0].boxes))


def test_mediapipe():
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    model = Path(os.environ.get('FACE_MODEL_PATH', '/models/face_landmarker.task'))
    assert model.is_file(), f'Missing model: {model}'
    bgr = cv2.imread(os.environ.get('TEST_FACE_IMAGE', '/opt/jetson-tests/assets/business-person.png'))
    assert bgr is not None, 'Missing test image'
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model), delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        t = time.perf_counter()
        result = detector.detect(image)
        print(f'MediaPipe={mp.__version__}, CPU, inference={(time.perf_counter()-t)*1000:.1f} ms')
    assert result.face_landmarks, 'No face detected in Google sample'
    assert len(result.face_landmarks) == len(result.face_blendshapes)
    for landmarks, blends in zip(result.face_landmarks, result.face_blendshapes):
        assert len(landmarks) == 478, f'Expected 478 landmarks, got {len(landmarks)}'
        assert len(blends) == 52, f'Expected 52 blendshapes, got {len(blends)}'
        jaw = next(c.score for c in blends if c.category_name == 'jawOpen')
        print(f'Landmarks={len(landmarks)}, blendshapes={len(blends)}, jawOpen={jaw:.3f}')


def main():
    tests = {'opencv': test_opencv, 'torch': test_torch, 'yolo': test_yolo, 'mediapipe': test_mediapipe}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', choices=list(tests), default=list(tests))
    args = parser.parse_args()
    print('Platform:', platform.machine(), '| Python:', platform.python_version())
    failed = []
    for name in args.only:
        try:
            tests[name]()
            print(f'[PASS] {name}', flush=True)
        except Exception:
            traceback.print_exc()
            print(f'[FAIL] {name}', flush=True)
            failed.append(name)
    print(f'Summary: {len(args.only)-len(failed)}/{len(args.only)} passed')
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
