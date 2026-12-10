
import cv2
import mediapipe as mp
import time
from pathlib import Path

# MediaPipe 설정
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# 모델 설정
options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(
            Path(__file__).parent / "face_landmarker.task"
        )
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=5,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# 웹캠 연결
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

last_timestamp = -1

try:
    with FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            # 좌우 반전
            frame = cv2.flip(frame, 1)

            # BGR 영상을 RGB로 변환
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # 증가하는 타임스탬프 생성
            timestamp = max(
                time.monotonic_ns() // 1_000_000,
                last_timestamp + 1
            )
            last_timestamp = timestamp

            # 얼굴 특징점 탐지
            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            height, width = frame.shape[:2]

            # 얼굴별 특징점 출력
            for face_landmarks in result.face_landmarks:
                for landmark in face_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame, (x, y),
                        1, (0, 255, 0), -1
                    )

            # 탐지된 얼굴 수 표시
            face_count = len(result.face_landmarks)

            cv2.putText(
                frame,
                f"Detected Faces: {face_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("MediaPipe Face Landmarker", frame)

            # Q 키 또는 ESC 키로 종료
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()