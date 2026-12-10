# voice_focus
| 번호 | 역할 | 이름 |
| --- | --- | :---: |
| 1 | Jetson | 임민호 |
| 2 |	음성 | 이재용 |
|3|	비전|	최모세 |
|4|	융합|	이남호 |

## 담당 업무

**최모세 · 비전**

| 일정 | 작업 위치 | 구분 | 할 일 | 완료 기준 | 선행 작업 |
| --- | --- | --- | --- | --- | --- |
| Day 1 | PC | 필수 | YOLO 인물·얼굴 검출 단독 데모 | 웹캠 영상에서 여러 명이 검출되는 화면을 확인 | — |
| Day 2 | PC | 필수 | 입술 랜드마크 다인 테스트 | MediaPipe로 3명 이상 입술 랜드마크를 확인하고 거리별 안정성 기록표 작성 | Day 1 ③ |
| Day 3 | PC | 필수 | 인물 추적(ID 유지)·얼굴 크롭 | 추적 모듈이 인물 ID·박스를 출력하고, 가려졌다 나타나도 ID가 유지되는지 확인 | Day 2 ③ |
| Day 4 | PC | 필수 | 발화 판단 규칙 구현 | 입 벌림 변화량과 VAD 시간 일치 규칙을 모듈로 구현 | Day 3 ③ |
| Day 5 | 보드 | 필수 | 입 움직임 모듈 Jetson 이식 | Jetson에서 입 움직임 판단 모듈이 동작 | Day 4 ③ |
| Day 6 | 보드 | 필수 | 입 움직임 다인 안정화 | Jetson에서 3명 이상의 입 움직임 판단이 안정적 | Day 5 ③ |
| Day 8 | 보드 | 필수 | 지연·맞음 비율 1차 측정 | 발화 시작→표시 지연과 화자 맞음 여부(수기 확인)를 기록 | Day 8 ① 첫 동작 |
| Day 9 | 보드 | 필수 | 맞음 비율 측정 정리 | 측정표와 오판 사례 목록 작성 | Day 8 ③ |
| Day 10 | 보드 | 필수 | 비전 오판 사례 개선 | Day 9 오판 사례 중 고칠 수 있는 항목을 수정 | Day 9 ③ |
| Day 11 | 보드 | 필수 | 최종 맞음 비율 측정 | 최종 맞음 비율과 오류 사례를 정리 | Day 10 ③ |

<details>
<summary>세부 작업 단계</summary>

**Day 1 · YOLO 인물·얼굴 검출 단독 데모**

- Ultralytics로 YOLO11 소형 모델을 PC에서 실행
- 웹캠 실시간 영상에 인물 박스를 표시
- 3명 이상이 화면에 있을 때 검출되는지 확인

**Day 2 · 입술 랜드마크 다인 테스트**

- MediaPipe Face Landmarker의 num_faces를 3 이상으로 두고 웹캠 영상을 입력
- 카메라와 사람 간 거리를 바꾸며 얼굴별 입술 랜드마크 유지 여부를 기록
- 불안정하면 얼굴 영역을 잘라 적용하는 방식과 비교

**Day 3 · 인물 추적(ID 유지)·얼굴 크롭**

- YOLO 내장 추적기(ByteTrack 등)를 적용
- 사람이 가려졌다 나타나도 ID가 유지되는지 확인
- 박스에서 얼굴 영역을 잘라내는 함수를 작성

**Day 4 · 발화 판단 규칙 구현**

- 입 벌림 비율(위·아래 입술 거리 ÷ 입 너비)을 계산
- 비율의 시간 변화량이 기준 이상이고 VAD 구간과 겹치면 발화로 판단
- 말하지 않는 입 움직임을 발화로 오판하는지 간단히 확인

**Day 5 · 입 움직임 모듈 Jetson 이식**

- 입 움직임 판단 모듈을 Jetson에 가져와 실행
- FPS와 지연을 측정
- 느리면 얼굴 크롭 해상도를 조정

**Day 6 · 입 움직임 다인 안정화**

- Jetson에서 3명 동시 입 움직임 판단을 확인
- 오판 사례를 기록
- 크롭·임계값을 조정해 다시 확인

**Day 8 · 지연·맞음 비율 1차 측정**

- 누가 언제 말하는지 적은 측정 대본을 준비
- 발화 시작→표시 지연을 기록
- 화자 귀속이 맞는지 수기로 확인해 기록

**Day 9 · 맞음 비율 측정 정리**

- 측정표를 정리
- 오판 사례를 영상 시각과 함께 기록하고 원인 가설을 적기

**Day 10 · 비전 오판 사례 개선**

- Day 9 오판 사례 중 고칠 수 있는 것을 고르기
- 수정 후 같은 사례로 다시 확인

**Day 11 · 최종 맞음 비율 측정**

- 측정 대본으로 맞음 비율을 다시 측정
- 오류 사례를 정리

</details>

공통 업무와 최신 진행 상태는 [Voice Focus 작업표](https://docs.google.com/spreadsheets/d/1VAoUZtMIKrxa0aBEbuFzzWiPScIsUTRI/edit?gid=1821804924#gid=1821804924)에서 확인할 수 있습니다.


## 구현 현황 · 비전 모듈 (2026-12-09 기준)

> 다음 내용은 `mosae` 브랜치의 실제 소스 파일에서 확인한 **구현 기능**입니다. 소스 존재는 실기기 시험 통과 또는 최종 성능 목표 달성과 다릅니다.

### 파일별 기능

| 파일 | 기능 및 출력 |
| --- | --- |
| [`main.py`](../../main.py) | YOLO11 small(`yolo11s.pt`)의 웹캠 인물 탐지 데모. CUDA 사용 가능 시 GPU, 아니면 CPU 선택 |
| [`face_landmark.py`](../../face_landmark.py) | MediaPipe Face Landmarker로 최대 5개 얼굴의 특징점을 영상에 표시 |
| [`person_tracking.py`](../../person_tracking.py) | YOLO11·ByteTrack 인물 ID 추적 및 추적 대상의 얼굴 후보 ROI 출력 |
| [`face_crop_function.py`](../../face_crop_function.py) | 사람 박스의 상단 영역을 이용한 얼굴 후보 크롭 및 다인 크롭 화면 |
| [`lip_distance_test.py`](../../lip_distance_test.py) | 최대 5명 대상 20초 간 거리별 입술 랜드마크 유지율·처리 FPS 실험, `lip_results/` CSV 저장 |
| [`lip_crop_comparison.py`](../../lip_crop_comparison.py) | 전체 프레임과 YOLO 머리 영역 ROI 방식의 입술 랜드마크 검출 비교 실험 코드 |
| [`occlusion_test.py`](../../occlusion_test.py) | 가림 전후 ByteTrack ID가 유지되는지 수동 시험하고 `occlusion_results/occlusion_results.csv`로 기록 |
| [`tracking_lip_output.py`](../../tracking_lip_output.py) | 인물 추적·얼굴 크롭·입술 좌표/MAR 통합 진단 출력. 수동 가림 레이블, nullable 데이터, JSONL 저장 옵션 |

### 주요 처리 구조

1. `YOLO("yolo11s.pt")`로 웹캠의 사람을 검출하고 ByteTrack으로 ID를 추적합니다.
2. 각 사람의 상단 영역을 얼굴 후보 ROI로 잘라 MediaPipe Face Landmarker에 전달합니다.
3. 크롭 기준 상대 좌표를 **원본 영상 좌표**로 환산하여 입술 특징점과 입 벌림 비율(MAR)을 계산합니다.
4. 추적 소실, 유효하지 않은 크롭, 입술 랜드마크 검출 실패 등의 경우 좌표/MAR을 `null`로 처리하는 진단 데이터 구조가 있습니다.
5. 프레임별 JSON 패킷에는 `frame_id`, `timestamp_monotonic_ns`, `timestamp_unix_ms`, `frame_width`, `frame_height`, `people`이 포함되고, 인물별 `track_id`, `person_xyxy`, `face_xyxy`, `mouth_visible`, `lip_landmarks`, `mar`, `status`가 기록됩니다.

**주의:** `tracking_lip_output.py`의 `mouth_visible`은 사용자가 마우스로 붙이는 **수동 가림 상태 레이블**입니다. 자동으로 발화 여부를 판단하는 `mouth_moving`과 동일하지 않으며, 오디오와의 시간 동기화·STT 화자 귀속은 별도 융합 처리가 필요합니다.

### 실행 준비 및 예시

웹캠, Python 환경과 `opencv-python`, `ultralytics`, `mediapipe`, `numpy` 등이 필요합니다. `main.py`는 `torch`도 사용합니다.

```bash
python -m pip install opencv-python ultralytics mediapipe numpy
python main.py
python face_landmark.py
python person_tracking.py
python face_crop_function.py
python lip_distance_test.py
python occlusion_test.py
python tracking_lip_output.py --save-jsonl
```

- `yolo11s.pt`와 `face_landmarker.task`는 사용 스크립트의 경로 규칙에 맞게 준비해야 합니다. **현재 브랜치 파일 목록에는 두 모델 파일이 없으므로** 모델을 준비하지 않은 상태에서 실행이 실패할 수 있습니다.
- `lip_distance_test.py`는 거리(m)와 시험 회차를 입력받으며, `lip_results/`에 프레임별 및 요약 CSV를 기록하도록 작성되어 있습니다.
- `occlusion_test.py`는 대상자·가림 시간·시험 회차를 지정하고 가림 전후 ID의 `SAME_ID`, `NEW_ID`, `NOT_RECOVERED`를 기록하도록 작성되어 있습니다.
- `tracking_lip_output.py`는 화면에서 **왼쪽 클릭=입 가림 없음**, **오른쪽 클릭=가림**, **가운데 클릭=판단 불가**, **U=레이블 초기화**, **Q=종료**입니다.
- **코드 검토상 `lip_crop_comparison.py`에는 비교용 함수 정의 뒤에 별도 웹캠 처리 코드가 이어집니다.** 바로 실행 가능한 완성된 벤치마크로 간주하기 전에 코드 정리와 실행 검증이 필요합니다.

### 통합 및 검증 과제

- `main`의 [공통 메시지 형식](https://github.com/lnh24390/voice_focus/blob/main/docs/message_format.md)에 맞춰 `track_id → person_id`, `person_xyxy → bbox_xyxy`, 추적 시각 → 세션 공통 `capture_ms` 변환을 정의해야 합니다.
- `mouth_visible`은 단순 가림 상태이므로 **자동 입 움직임 `mouth_moving` 판정 알고리즘을 추가/연결하고 실제 발화와의 정확도를 검증**해야 합니다.
- 가림 테스트 결과, 거리별 유지율, 처리 FPS, Jetson 이식·3명 이상 장시간 안정성은 실제 로그와 결과표를 근거로 확정해야 합니다.
- 데이터 출력 예시의 `status`는 진단 상태이며 STT의 확정 발화 메시지를 대신하지 않습니다.

