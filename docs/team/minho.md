# voice_focus
| 번호 | 역할 | 이름 |
| --- | --- | :---: |
| 1 | Jetson | 임민호 |
| 2 |	음성 | 이재용 |
|3|	비전|	최모세 |
|4|	융합|	이남호 |

## 담당 업무

**임민호 · Jetson**

| 일정 | 작업 위치 | 구분 | 할 일 | 완료 기준 | 선행 작업 |
| --- | --- | --- | --- | --- | --- |
| Day 1 | 보드 | 필수 | Jetson 상태 점검, NVMe 구성 | JetPack 6.2.1(L4T 36.4.7) 확인, 성능 모드 적용 가능 여부와 유휴 메모리(GB) 기록, NVMe에 작업·모델 폴더 구성 | — |
| Day 1 | 보드 | 필수 | Jetson 라이브러리·컨테이너 설치 착수 (④와 짝) | PyTorch, Ultralytics, OpenCV 설치 시도와 막힌 곳 기록 (완료는 Day 2) | — |
| Day 2 | 보드 | 필수 | Jetson 라이브러리 설치 완료·문서화 | PyTorch, Ultralytics, OpenCV, MediaPipe import 성공, 설치 절차 문서로 재현 가능 | Day 1 ① 설치 착수 |
| Day 3 | 보드 | 필수 | 검출·추적 Jetson 이식 | Jetson에서 검출·추적이 돌고 FPS를 기록 | Day 2 ① 완료 |
| Day 4 | 보드 | 필수 | USB 마이크 장치 인식 확인 | 마이크 도착 시 Jetson에서 장치 인식·녹음 확인. 미도착이면 웹캠 마이크 유지 | 마이크 도착 |
| Day 5 | 보드 | 필수 | 동시 구동 환경·메모리 측정 | STT·검출·랜드마크를 함께 돌리며 tegrastats 로그를 저장하고 메모리·지연 기록 | 게이트 2 |
| Day 6 | 보드 | 필수 | 동시 구동·메모리 최적화 | 병목 1~2곳을 찾아 설정을 바꾸고 전후 메모리·지연을 비교 | Day 5 ① |
| Day 7 | 보드 | 필수 | Jetson 통합 준비 | 통합 코드를 Jetson에서 실행해 환경 차이 목록 작성 | Day 6 ① |
| Day 8 | 보드 | 필수 | Jetson 통합·3명 첫 동작 (④와 짝) | Jetson에서 3명 말풍선이 처음 동작 | Day 7 통합 테스트 |
| Day 9 | 보드 | 선택 | 변환 모델 적용·동시 구동 재측정(채택 시) | 채택 모델로 동시 구동 시 메모리·지연을 다시 측정 | Day 8 ② 변환 |
| Day 10 | 보드 | 필수 | 안정화·연속 구동 테스트 | 시연 시나리오로 연속 구동해도 비정상 종료가 없음 | 게이트 3 |
| Day 11 | 보드 | 필수 | 최종 지표 측정(지연·FPS·메모리) | 최종값을 표로 기록 | Day 10 ① |

<details>
<summary>세부 작업 단계</summary>

**Day 1 · Jetson 상태 점검, NVMe 구성**

- JetPack 버전 확인(예: cat /etc/nv_tegra_release) 후 결과를 기록
- 성능 모드 적용 가능 여부를 확인하고, tegrastats로 유휴 메모리를 기록
- NVMe 마운트를 확인하고 작업 폴더·모델 폴더를 만들어 권한을 확인

**Day 1 · Jetson 라이브러리·컨테이너 설치 착수 (④와 짝)**

- 설치 방식(컨테이너 또는 직접 설치)을 하나 고르고 근거를 기록
- PyTorch를 설치하고 torch.cuda.is_available()이 True인지 확인
- Ultralytics·OpenCV 설치를 시도하고 막힌 오류 메시지를 기록해 공유

**Day 2 · Jetson 라이브러리 설치 완료·문서화**

- Day 1에 막힌 오류를 해결하고 import 테스트 스크립트(PyTorch·Ultralytics·OpenCV·MediaPipe)를 작성·실행
- MediaPipe 설치가 실패하면 대체 랜드마크 모델(ONNX·TensorRT) 사용 여부를 결정
- 설치 절차를 단계별 문서로 정리하고 다른 사람이 따라해 재현되는지 확인

**Day 3 · 검출·추적 Jetson 이식**

- PC의 검출·추적 코드를 Jetson에 가져와 실행
- 해상도 조건을 기록하며 FPS를 측정
- 느리면 해상도를 낮추거나 TensorRT 변환을 검토

**Day 4 · USB 마이크 장치 인식 확인**

- 마이크를 연결하고 Jetson의 장치 목록에 보이는지 확인(예: arecord -l)
- 녹음해 재생하고 STT 입력으로 쓸 수 있는지 확인
- 미도착이면 웹캠 마이크를 유지하고 도착 예정일을 갱신

**Day 5 · 동시 구동 환경·메모리 측정**

- tegrastats 로그 기록을 시작
- STT·검출·랜드마크를 하나씩 켜며 메모리 증가량을 기록
- 모두 함께 켠 상태의 지연·메모리를 기록

**Day 6 · 동시 구동·메모리 최적화**

- 로그에서 메모리·지연 병목 1~2곳을 지목
- 모델 크기·해상도·프레임 간격 등 설정을 하나씩 바꾸며 시도
- 변경 전후 메모리·지연을 표로 비교

**Day 7 · Jetson 통합 준비**

- 통합 코드를 Jetson에 가져와 실행
- PC와 다른 점(경로·버전)을 목록으로 작성
- 해결 가능한 항목부터 수정

**Day 8 · Jetson 통합·3명 첫 동작 (④와 짝)**

- Jetson에서 전체 파이프라인을 실행
- 3명이 앉아 발화하고 말풍선을 확인
- 막힌 부분을 기록하고 수정

**Day 9 · 변환 모델 적용·동시 구동 재측정(채택 시)**

- 채택된 모델로 전체 파이프라인을 구동
- 메모리·지연을 다시 측정해 기록(채택하지 않았다면 이 항목은 생략)

**Day 10 · 안정화·연속 구동 테스트**

- 시연 시나리오로 장시간 연속 구동
- tegrastats로 메모리 증가·비정상 종료를 확인

**Day 11 · 최종 지표 측정(지연·FPS·메모리)**

- 확정된 빌드로 지연·FPS·메모리를 다시 측정
- 최종값을 표로 기록하고 목표값과 비교

</details>

공통 업무와 최신 진행 상태는 [Voice Focus 작업표](https://docs.google.com/spreadsheets/d/1VAoUZtMIKrxa0aBEbuFzzWiPScIsUTRI/edit?gid=1821804924#gid=1821804924)에서 확인할 수 있습니다.

## 장치 및 사양

아래 표는 `minho` 브랜치에 기록된 장치 사양입니다. 위의 Day 1 표에는 초기 점검 목표 버전이 기재되어 있습니다.

| 장치 | Jetson Orin Nano |
| --- | :---: |
| JetPack | 6.2.3 |
| Python | 3.10.12 |
| L4T | 36.5.2 |
| 아키텍처 | aarch64 (ARM64) |
| CUDA | 12.6 |
| Ubuntu | 22.04 |

# 설치 과정 (Jetson 라이브러리·컨테이너 설치 착수 (①와 짝))

## 컨테이너 생성 
```
sudo docker run -it \  
    --name [ name  ] \             
    --runtime=nvidia \  
    --network=host \  
    --ipc=host \  
    -v ~/jetson-project:/workspace \  
    -w /workspace \  
    --entrypoint /bin/bash \  
    jetson-av:stable
```
