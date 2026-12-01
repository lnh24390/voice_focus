import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# 실험 설정
NUM_PEOPLE = 5
HEAD_RATIO = 0.45
PADDING = 0.08

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# 실험 설정
NUM_PEOPLE = 5
HEAD_RATIO = 0.45
PADDING = 0.08


# 1. 얼굴 Crop 함수 정의
def crop_face(frame, box,
              head_ratio=0.45, padding=0.08):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width <= 0 or box_height <= 0:
        return None, None

    pad = int(box_width * padding)

    fx1 = max(0, x1 - pad)
    fy1 = max(0, y1 - pad)

    fx2 = min(w, x2 + pad)
    fy2 = min(
        h, y1 + int(box_height * head_ratio) + pad
    )

    if fx2 <= fx1 or fy2 <= fy1:
        return None, None

    face_crop = frame[fy1:fy2, fx1:fx2].copy()

    return face_crop, (fx1, fy1, fx2, fy2)


# 2. YOLO11 모델 불러오기
model_path = Path(__file__).parent / "yolo11s.pt"
yolo = YOLO(str(model_path))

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

        # ID별 얼굴 이미지 저장
        face_crops = {}

        if boxes is not None and boxes.id is not None:

            coordinates = boxes.xyxy.cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist()

            for box, track_id in zip(
                coordinates, track_ids
            ):

                # 5. 얼굴 Crop 함수 호출
                face, crop_box = crop_face(
                    frame,
                    box,
                    HEAD_RATIO,
                    PADDING
                )

                if face is None:
                    continue

                # ID별 얼굴 이미지 관리
                face_crops[track_id] = face

                x1, y1, x2, y2 = map(int, box)
                fx1, fy1, fx2, fy2 = crop_box

                # 인물 영역 표시
                cv2.rectangle(
                    display,
                    (x1, y1), (x2, y2),
                    (255, 100, 0), 2
                )

                # 얼굴 Crop 영역 표시
                cv2.rectangle(
                    display,
                    (fx1, fy1), (fx2, fy2),
                    (0, 255, 0), 2
                )

                # 추적 ID 표시
                cv2.putText(
                    display,
                    f"ID: {track_id}",
                    (fx1, max(25, fy1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0), 2
                )

        # 6. 5인 얼굴 Crop 출력 화면 생성
        panel = np.zeros(
            (240, NUM_PEOPLE * 200, 3),
            dtype=np.uint8
        )

        for i, (track_id, face) in enumerate(
            sorted(face_crops.items())[:NUM_PEOPLE]
        ):

            fh, fw = face.shape[:2]

            scale = min(180 / fw, 190 / fh)

            resized = cv2.resize(
                face,
                (
                    max(1, int(fw * scale)),
                    max(1, int(fh * scale))
                )
            )

            rh, rw = resized.shape[:2]

            px = i * 200 + (200 - rw) // 2
            py = 40 + (190 - rh) // 2

            panel[
                py:py + rh,
                px:px + rw
            ] = resized

            cv2.putText(
                panel,
                f"ID: {track_id}",
                (i * 200 + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0), 2
            )

        # 7. 탐지 인원 표시
        cv2.putText(
            display,
            f"Face Crops: {len(face_crops)} / 5",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255), 2
        )

        # 8. 결과 화면 출력
        cv2.imshow("Person Tracking", display)
        cv2.imshow("Face Crop Results", panel)

        # Q 또는 ESC로 종료
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()