# voice_focus
| 번호 | 역할 | 이름 |
| --- | --- | :---: |
| 1 | Jetson | 임민호 |
| 2 |	음성 | 이재용 |
|3|	비전|	최모세 |
|4|	융합|	이남호 |

## 담당 업무

**이재용 · 음성·STT**

| 일정 | 작업 위치 | 구분 | 할 일 | 완료 기준 | 선행 작업 |
| --- | --- | --- | --- | --- | --- |
| Day 1 | PC | 필수 | STT 단독 데모(웹캠 마이크) | 한국어 STT 후보 1종이 PC에서 동작하고, 1~2m 거리 발화의 인식 결과를 기록 | — |
| Day 1 | PC | 필수 | STT 학습 데이터 소스·라이선스 확정 | 후보(AI Hub, Zeroth-Korean, Common Voice 등)의 이용 조건을 표로 정리해 소스를 확정하고, 학습/평가 데이터 분리 규칙을 기록 | — |
| Day 2 | PC | 필수 | 기준 STT 모델 오류율(CER) 측정 | 평가 데이터로 CER과 지연을 표로 기록해 파인튜닝 비교 기준으로 보관 | Day 1 ② 데이터 확정 |
| Day 3 | 보드 | 필수 | STT 후보 2종 Jetson 비교 | 지연·정확도·메모리 비교표 작성 | Day 2 게이트 1 |
| Day 3 | PC | 필수 | STT 파인튜닝 환경 설정 (④ 지원) | PC(RTX 4060)에서 학습 코드가 소형 모델로 실행되고 VRAM 사용량을 기록 | Day 2 ② 기준 CER |
| Day 4 | PC | 필수 | STT 비교 마무리, 1차 학습 시작 | 비교표 완료, 1차 학습을 실행해 백그라운드로 진행 | Day 3 ② |
| Day 5 | PC | 필수 | STT 모듈 스트리밍화 시작 | 마이크 입력을 끊지 않고 발화 단위로 텍스트(시작·종료 시각)를 출력 | 게이트 2 |
| Day 5 | PC | 필수 | STT 파인튜닝 본 학습 시작 | 1차 학습 결과를 보고 설정을 조정해 본 학습을 시작(백그라운드) | Day 4 ② 1차 학습 |
| Day 6 | 보드 | 필수 | STT 모듈 Jetson 이식 | Jetson에서 스트리밍 STT가 텍스트를 출력 | Day 5 ② 스트리밍화 |
| Day 6 | PC | 필수 | 학습 모니터링 | 학습 곡선·로그를 저장하고 이상이 있으면 중단·재설정 | Day 5 ② 본 학습 |
| Day 7 | PC | 필수 | 학습 결과 평가·채택 판단 | 학습 전후 CER·지연 비교표를 만들고 채택 여부 결정. 나쁘면 기존 모델 사용 | Day 6 ② 학습 모니터링 |
| Day 8 | 보드 | 선택 | 학습 모델 변환·Jetson 측정(채택 시) | CTranslate2 형식으로 변환해 Jetson에서 지연·메모리를 측정 (① 지원) | Day 7 ② 채택 판단 |
| Day 10 | PC | 필수 | STT 최종 모델 확정·적용 | 채택 모델 또는 기존 모델을 확정하고 설정을 고정 | Day 7 ② 채택 판단 |
| Day 11 | PC | 필수 | STT 학습 결과 정리 | 학습 전후 CER 비교표, 학습 설정, 데이터 출처·라이선스를 한 문서로 정리 | Day 10 ② |

<details>
<summary>세부 작업 단계</summary>

**Day 1 · STT 단독 데모(웹캠 마이크)**

- 한국어 STT 후보 1종(예: faster-whisper 소형 모델)을 PC에 설치
- 웹캠 마이크로 짧은 한국어 문장을 녹음해 텍스트로 출력
- 마이크에서 1m, 2m 거리로 같은 문장을 읽어 인식 결과를 기록

**Day 1 · STT 학습 데이터 소스·라이선스 확정**

- 후보 3개 이상의 규모·이용 조건(비영리 연구 여부, 재배포, 신청 필요 여부)을 표로 정리
- 팀 논의로 소스를 확정(현재 미정). 이용 조건이 맞지 않으면 후보를 교체
- 학습/평가 데이터 분리 규칙과 폴더 구조를 기록

**Day 2 · 기준 STT 모델 오류율(CER) 측정**

- 평가 데이터 목록과 정답 텍스트를 준비
- CER 계산 스크립트를 작성(문자 단위 편집 거리)
- 기준 모델로 평가 데이터 전체를 실행해 CER·지연을 표로 기록

**Day 3 · STT 후보 2종 Jetson 비교**

- 후보 2종을 Jetson에 설치
- 같은 음성으로 지연과 메모리(tegrastats)를 측정
- 인식 결과를 비교해 비교표를 작성

**Day 3 · STT 파인튜닝 환경 설정 (④ 지원)**

- PC에 PyTorch·Transformers 학습 환경을 설치하고 CUDA 인식을 확인(④가 환경 구성을 도움)
- 학습 대상을 고름: Whisper tiny·base 전체 학습 또는 small + LoRA 중 8GB VRAM에 맞는 것(후보, 확정 아님)
- 데이터를 학습 형식으로 변환하고 소량으로 학습 코드가 도는지 확인, VRAM 사용량을 기록

**Day 4 · STT 비교 마무리, 1차 학습 시작**

- 비교표를 보고 STT 후보 1종을 정함(게이트 2에서 확정)
- 짧은 설정으로 1차 학습을 실행하고 로그를 저장
- 학습이 백그라운드로 계속 도는지 확인

**Day 5 · STT 모듈 스트리밍화 시작**

- 마이크 입력을 작은 조각(청크)으로 계속 읽기
- VAD로 발화 구간을 자르기
- 구간마다 STT를 호출해 시작·종료 시각을 붙여 출력

**Day 5 · STT 파인튜닝 본 학습 시작**

- 1차 학습 로그를 확인(손실 감소·메모리)
- 학습률·스텝 등 설정을 조정
- 본 학습을 실행하고 체크포인트 저장 위치를 확인

**Day 6 · STT 모듈 Jetson 이식**

- Jetson에서 스트리밍 STT를 실행
- 발화 끝→텍스트 출력 지연과 메모리를 측정
- 느리면 더 작은 모델이나 설정으로 조정

**Day 6 · 학습 모니터링**

- 학습 곡선(손실)과 로그를 저장
- 메모리 부족·손실 발산 같은 이상이 있으면 중단하고 설정을 바꿔 재시작
- 체크포인트를 보관

**Day 7 · 학습 결과 평가·채택 판단**

- 평가 데이터로 학습 모델의 CER·지연을 측정
- 기준 모델과 비교표를 작성
- 채택 여부를 결정(기존 모델보다 나쁘면 기존 모델 사용)하고 팀에 공유

**Day 8 · 학습 모델 변환·Jetson 측정(채택 시)**

- 학습 모델을 CTranslate2 형식으로 변환(채택된 경우만)
- Jetson에서 모델을 로드하고 지연·메모리를 측정(① 지원)
- 기존 모델과 지연·메모리를 비교

**Day 10 · STT 최종 모델 확정·적용**

- 채택 모델 또는 기존 모델을 확정
- 설정을 고정하고 모델 파일 위치를 문서에 기록

**Day 11 · STT 학습 결과 정리**

- 학습 전후 CER 비교표를 정리
- 학습 설정과 데이터 출처·라이선스를 한 문서로 정리

</details>

## 2026-12-09 기준 · 음성/STT 브랜치 구현 현황

> 아래 내용은 `jeayong` 브랜치에 실제 저장된 소스와 데이터 메타데이터를 기준으로 정리한 구현 현황입니다. 최초 일정표의 완료 기준을 모두 충족했다는 의미는 아닙니다. 각 명령은 저장소 루트에서 실행합니다.

### 구현된 구성요소

| 파일 | 구현 내용 |
| --- | --- |
| [`compare_stt.py`](../../compare_stt.py) | 마이크 레벨 확인·거리별 문장 녹음, STT 후보 평가 및 CER 계산, 결과 CSV 재채점, 교실 소음 녹음·SNR별 합성, 긴 대화 녹음·발화 분할, `selftest` |
| [`prepare_zeroth.py`](../../prepare_zeroth.py) | Zeroth-Korean Parquet 수집/읽기, 음성·텍스트 전처리, 화자 기준 train/dev 분리, TSV 매니페스트 및 보고서 생성 |
| [`finetune_whisper.py`](../../finetune_whisper.py) | 한국어 Whisper 학습·평가 파이프라인. 전체 파인튜닝/LoRA, mixed precision, gradient accumulation/checkpointing, 데이터 증강 및 고정 평가셋 지원 |
| [`check_train_env.py`](../../check_train_env.py) | 학습 의존성·CUDA/VRAM·bf16·FLAC 지원·디스크 여유 점검 |
| [`debug_audio.py`](../../debug_audio.py), [`debug_sherpa.py`](../../debug_sherpa.py) | 입력 음향 지표 및 sherpa-onnx 디코딩 점검용 진단 스크립트 |

### 데이터 준비 현황

[`data/manifests/zeroth_report.json`](../../data/manifests/zeroth_report.json)에 기록된 결과:

| 항목 | 발화 수 | 음성 길이 |
| --- | ---: | ---: |
| train | 19,569개 | 45.4시간 |
| dev | 300개 | 0.72시간 |
| test_zeroth | 457개 | 1.19시간 |

- 소스: `kresnik/zeroth_korean`; 난수 시드 42; 숫자 표기 정규화 적용.
- train 화자 102명, dev 분리 화자 3명(`109`, `123`, `195`). dev 화자의 발화 554개 및 dev와 문장이 겹치는 2,140개를 학습 분리 과정에서 제외했다고 보고됨.
- 공식 test의 457개 문장 가운데 416개가 train 문장과 겹친다고 보고되었습니다. **따라서 해당 공식 test 결과만으로 일반화 성능 향상을 주장해서는 안 됩니다.** 별도의 중복 없는 고정 평가셋 결과를 확인해야 합니다.
- 저장소에는 `data/ref.tsv`, `data/wavs/`의 거리별 녹음, `dialogue.wav` 및 `dialogue_raw.wav` 등 시험용 음성 파일도 있습니다. 파일 존재만으로 인식 성공·CER 개선 여부를 판정하지 않습니다.

### 주요 실행 명령

필요한 Python 패키지, STT 모델 파일과 마이크/학습 장치를 먼저 준비하세요. 특정 백엔드는 별도 모델 또는 런타임이 필요합니다.

```bash
# 학습 환경 점검
python check_train_env.py

# CER 및 음성 처리 로직의 자체 테스트
python compare_stt.py selftest

# 마이크 입력 레벨 확인과 1m 발화 녹음
python compare_stt.py level
python compare_stt.py record --dist 1m

# faster-whisper를 사용한 평가 (모델/장치 준비 필요)
python compare_stt.py eval --backends faster-whisper:base --device cuda --out results.csv

# 소음 조건별 테스트 데이터 합성
python compare_stt.py mix --snr 20 10 5 --pink

# Zeroth-Korean 매니페스트 생성 (다운로드 가능 환경 또는 로컬 Parquet 필요)
python prepare_zeroth.py --digits

# Whisper 학습 코드 소량 점검 / 본 학습 구성 예시
python finetune_whisper.py --smoke --num-workers 0
python finetune_whisper.py --model openai/whisper-base --method full --out runs/run1
```

`compare_stt.py eval`의 백엔드 인자 표기는 실행 중 `python compare_stt.py eval --help` 및 소스의 `build_backends()`에서 다시 확인하세요. 위 명령은 실행 예시이며 이 문서를 갱신하면서 실제 학습이나 실시간 인식을 수행하지 않았습니다.

### 현재 검증 상태 및 후속 작업

| 영역 | 확인한 상태 | 다음 검증 |
| --- | --- | --- |
| STT 후보 평가 | 평가·CER 계산 기능 구현 | 같은 음원에서 모델별 CER·처리 시간 측정 결과 정리 |
| 녹음/소음 분석 | 거리별 녹음·SNR 합성·대화 분할 코드와 일부 음성 자료 존재 | 실제 녹음 장비에서 재실행 및 조건별 비교 |
| 학습 데이터 | Zeroth 분할 매니페스트·보고서 존재 | 데이터 이용 조건 확인 및 평가셋 중복 관리 |
| Whisper 파인튜닝 | 전체 학습/LoRA, smoke test, 평가 코드 구현 | 학습 로그·체크포인트·학습 전후 CER 검증 |
| 실시간 스트리밍 STT | 이 브랜치의 파일 목록에서 별도 스트리밍 STT 실행 모듈을 확인하지 못함 | VAD 연동, 확정 발화 구간과 시간정보 출력 |
| Jetson 이식 | 이 브랜치에 실기기 실행 결과·지연·메모리 비교가 확인되지 않음 | 장치에서 실행 후 지연·CER·메모리 측정 및 기록 |

성능 수치, 파인튜닝 완료 여부, 최종 모델 채택 여부는 근거 로그가 확인된 뒤 README에 추가해야 합니다. 팀 통합을 위한 STT 출력은 확정 발화 기준 `session_id`, `utterance_id`, `start_ms`, `end_ms`, `is_final`, `text` 등 공통 메시지 형식과 맞춰 검증해야 합니다.

---

공통 업무와 최신 진행 상태는 [Voice Focus 작업표](https://docs.google.com/spreadsheets/d/1VAoUZtMIKrxa0aBEbuFzzWiPScIsUTRI/edit?gid=1821804924#gid=1821804924)에서 확인할 수 있습니다.
