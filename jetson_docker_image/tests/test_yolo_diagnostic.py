"""Offline YOLO smoke test. Run each configuration in a fresh container."""
import argparse
import os
from pathlib import Path

import cv2
import torch
import ultralytics
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--quantize', type=int, choices=(16, 32), default=32)
    args = parser.parse_args()
    if args.device == 'cpu' and args.quantize != 32:
        parser.error('Use FP32 for CPU testing')
    if args.imgsz <= 0:
        parser.error('imgsz must be positive')

    weights = Path(os.environ.get('YOLO_MODEL_PATH', '/ultralytics/yolo26n.pt'))
    image_path = Path(os.environ.get('TEST_FACE_IMAGE', '/opt/jetson-tests/assets/business-person.png'))
    assert weights.is_file(), f'Missing weights: {weights}'
    image = cv2.imread(str(image_path))
    assert image is not None, f'Missing image: {image_path}'
    gpu = args.device.startswith('cuda')
    print(f'Ultralytics={ultralytics.__version__}, torch={torch.__version__}, CUDA={torch.version.cuda}', flush=True)
    print(f'Requested device={args.device}, imgsz={args.imgsz}, FP{args.quantize}', flush=True)
    if gpu:
        assert torch.cuda.is_available(), 'CUDA unavailable'
        print('GPU:', torch.cuda.get_device_name(0), flush=True)
        free, total = torch.cuda.mem_get_info(0)
        print(f'CUDA memory before: free={free/2**20:.0f} MiB, total={total/2**20:.0f} MiB', flush=True)
    model = YOLO(str(weights))
    print('Original model before:', next(model.model.parameters()).device, flush=True)
    results = model.predict(source=image, device=args.device, imgsz=args.imgsz,
                            quantize=args.quantize, batch=1, save=False, verbose=True)
    if gpu:
        torch.cuda.synchronize(0)
    predictor = model.predictor
    backend = predictor.model
    param = next(backend.model.parameters())
    print('Results count:', len(results), flush=True)
    print('Original model after:', next(model.model.parameters()).device, flush=True)
    print('Predictor device:', predictor.device, flush=True)
    print('Backend parameter device:', param.device, flush=True)
    print('Backend parameter dtype:', param.dtype, flush=True)
    assert len(results) == 1, f'Expected 1 result, got {len(results)}'
    expected = torch.device(args.device)
    assert torch.device(predictor.device) == expected, f'Unexpected predictor device: {predictor.device}'
    assert param.device == expected, f'Unexpected backend device: {param.device}'
    dtype = torch.float16 if args.quantize == 16 else torch.float32
    assert param.dtype == dtype, f'Unexpected backend dtype: {param.dtype}'
    boxes = results[0].boxes
    assert boxes is not None, 'Missing detection results'
    assert torch.isfinite(boxes.data).all().item(), 'Non-finite detection output'
    print(f'Detected objects: {len(boxes)}, result device: {boxes.data.device}', flush=True)
    print('Speed (ms):', results[0].speed, flush=True)
    if gpu:
        print(f'Peak PyTorch allocated: {torch.cuda.max_memory_allocated(0)/2**20:.0f} MiB', flush=True)
    print(f'[PASS] YOLO {args.device} FP{args.quantize}', flush=True)


if __name__ == '__main__':
    main()
