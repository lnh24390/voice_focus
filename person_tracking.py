import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# 1. 모델 불러오기
model_path = Path(__file__).parent / "yolo11s.pt"
yolo = YOLO(str(model_path))

# 2. 실험 설정
NUM_PEOPLE = 5
HEAD_FRACTION = 0.45

# 3. 웹캠 연결
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

try:
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        h, w = frame.shape[:2]
        display = frame.copy()

        # 4. ByteTrack 인물 추적
        results = yolo.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.1,
            imgsz=640,
            verbose=False
        )

        boxes = results[0].boxes
        face_crops = {}

        # 5. 인물별 ID 및 좌표 추출
        if boxes is not None and boxes.id is not None:

            coordinates = boxes.xyxy.int().cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist()

            for box, track_id in zip(coordinates, track_ids):

                x1, y1, x2, y2 = box

                # 영상 범위 제한
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                # 6. ID별 얼굴 후보 영역 Crop
                head_y2 = y1 + int(
                    (y2 - y1) * HEAD_FRACTION
                )

                face_crop = frame[y1:head_y2, x1:x2]

                if face_crop.size == 0:
                    continue

                face_crops[track_id] = face_crop.copy()

                # ID마다 다른 색상 지정
                color = (
                    (track_id * 67) % 200 + 55,
                    (track_id * 37) % 200 + 55,
                    (track_id * 97) % 200 + 55
                )

                # 인물 바운딩 박스
                cv2.rectangle(
                    display, (x1, y1), (x2, y2),
                    color, 2
                )

                # 얼굴 후보 영역 표시
                cv2.rectangle(
                    display, (x1, y1), (x2, head_y2),
                    (0, 255, 0), 2
                )

                # 추적 ID 표시
                cv2.putText(
                    display,
                    f"ID: {track_id}",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2
                )

        # 7. 추적 인원 표시
        cv2.putText(
            display,
            f"Tracked: {len(face_crops)} / {NUM_PEOPLE}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 255), 2
        )

        # 8. 얼굴 Crop 미리보기 화면
        panel = np.zeros(
            (220, NUM_PEOPLE * 200, 3),
            dtype=np.uint8
        )

        for i, (track_id, crop) in enumerate(
            sorted(face_crops.items())[:NUM_PEOPLE]
        ):
            ch, cw = crop.shape[:2]

            scale = min(190 / cw, 180 / ch)

            resized = cv2.resize(
                crop,
                (max(1, int(cw * scale)),
                 max(1, int(ch * scale)))
            )

            rh, rw = resized.shape[:2]

            px = i * 200 + (200 - rw) // 2
            py = 30 + (180 - rh) // 2

            panel[py:py + rh, px:px + rw] = resized

            cv2.putText(
                panel,
                f"ID: {track_id}",
                (i * 200 + 10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        # 9. 화면 출력
        cv2.imshow("YOLO11 ByteTrack", display)
        cv2.imshow("Tracked Face Crops", panel)

        # Q 또는 ESC로 종료
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()