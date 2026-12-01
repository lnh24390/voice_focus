# voice_focus

## 담당

| 번호 | 역할 | 이름 | 지점 |
| --- | --- | --- | :---: |
| 1 | Jetson | 임민호 |<https://github.com/lnh24390/voice_focus/tree/minho>
| 2 |	음성 | 이재용 |<https://github.com/lnh24390/voice_focus/tree/jeayong>
|3|	비전|	최모세 |<https://github.com/lnh24390/voice_focus/tree/mosae>
|4|	융합|	이남호 |<https://github.com/lnh24390/voice_focus/tree/namho>

### 공통 업무

아래는 작업표에서 담당이 **전원**으로 지정된 필수 업무입니다. 최신 진행 상태와 개인별 업무는 [Voice Focus 작업표](https://docs.google.com/spreadsheets/d/1VAoUZtMIKrxa0aBEbuFzzWiPScIsUTRI/edit?gid=1821804924#gid=1821804924)에서 확인할 수 있습니다.

| 일정 | 작업 위치 | 공통 업무 | 완료 기준 |
| --- | --- | --- | --- |
| Day 2 | Jetson | 게이트 1 점검 | Jetson에서 YOLO·MediaPipe·STT를 각각 실행하고 화면이나 로그를 남깁니다. 미달 항목은 원인을 정리하고 계획서의 대안을 협의합니다. |
| Day 4 | Jetson | 인터페이스·성능 목표값 합의 | 모듈 간 데이터 형식을 확정하고 지연 시간, 화자 매칭 정확도, FPS의 목표값을 합의합니다. |
| Day 4 | Jetson | 게이트 2 점검 | STT 방식을 한 가지로 결정하고 인터페이스 문서를 확정해 버전을 표시합니다. |
| Day 7 | PC | PC 통합 테스트 | 전체 파이프라인을 실행해 화자별 STT 텍스트가 말풍선에 표시되는지 확인하고, 발견한 문제를 모듈별 담당자에게 배정합니다. |
| Day 9 | Jetson | 3명 시연 점검 | 3명 시연 시나리오를 처음부터 끝까지 한 번 수행하고, 발견한 버그와 Day 10 수정 담당을 정리합니다. |
| Day 9 | Jetson | 게이트 3 점검 | Jetson에서 3명 시연이 동작하는지 확인합니다. 미달이면 Day 10~11 작업 범위 조정을 협의합니다. |
| Day 11 | PC | 문서화 시작 | 각자 맡은 모듈의 설명 초안을 작성합니다. |
| Day 12 | PC·Jetson | 문서화 마무리 | 실행 방법, 모듈 설명, 측정 결과를 한 문서로 정리합니다. |
| Day 12 | Jetson | 시연 리허설 | 시나리오대로 끝까지 한 번 시연하고 소요 시간과 보완할 부분을 기록합니다. |
| Day 12 | Jetson | 최종 시연·결과 정리 | 최종 시연을 마치고 지연 시간, 화자 매칭 정확도, 문자 오류율(CER) 비교 결과를 한 장으로 정리합니다. |

## 프로젝트 문서

- 실시간 자막 시스템의 개발 배경, 구성, 추진 일정과 검증 계획을 정리했습니다. [프로젝트 수행계획서](https://docs.google.com/document/d/1JeGlGCsKwL7tt9XcfGnl0qA_tdnhMQhP/edit#heading=h.5mtpw8vlgiji)
- 오디오·비전 융합 실시간 자막 프로토타입의 기능, 성능, 인터페이스와 검증 기준을 정리했습니다. [요구사항 명세서](https://docs.google.com/document/d/1G0p3e8qiZRAlw7C18ZzUILZIxEHK2cvl/edit#heading=h.bd299wrb2v53)
