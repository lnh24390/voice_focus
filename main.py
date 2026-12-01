
from ultralytics import YOLO
import torch

# YOLO11 Small 모델 불러오기
model = YOLO("yolo11s.pt")

# GPU 사용 가능 여부 확인
device = 0 if torch.cuda.is_available() else "cpu"

print("사용 장치:", device)

# 실시간 웹캠 객체 탐지
model.predict(
    source=0,
    show=True,
    conf=0.5,
    imgsz=640,
    device=device,
    save=False
)
