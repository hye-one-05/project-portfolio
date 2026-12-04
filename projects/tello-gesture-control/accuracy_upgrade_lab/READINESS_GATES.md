# Readiness Gates

`pipeline_status.py`는 작업 단계를 다음 gate로 분리합니다.

| 단계 | 통과 증거 |
|---|---|
| Tooling | 필수 파일 존재 + 전체 자동 테스트 통과 |
| Dataset | `audit_dataset.py`의 모든 품질 gate 통과 |
| Model | `exported_model/gesture_recognizer.task` 존재 |
| Threshold | validation 기반 START/LAND safety gate 통과 |
| Personal calibration | 전후 이동 분리 및 손바닥 수평 gate 통과 |
| Offline evaluation | untouched test split의 정확도 gate 통과 |
| Timeline evaluation | 실제 손 전체 명령의 F1·응답시간·위험 오작동 gate 통과 |
| Performance | 실제 손 이미지 기반 p95 측정 완료 |
| Simulation | 위 모든 소프트웨어 gate 통과 |
| Hardware | `hardware_validation.json`의 단계별 실기 시험 완료 |
| Real flight integration | Simulation과 Hardware 모두 통과 |

현재 상태 확인:

```powershell
python -m accuracy_upgrade_lab.pipeline_status
```

`real_flight_integration_ready`가 `false`인 동안 개선 모델을 기존 실제 비행 코드에 연결하지 않습니다.

## 개인 동작 보정 기준

- 정지·전진·후진 구간에서 각각 계산 가능한 속도 표본이 10개 이상이어야 합니다.
- 실제 이동의 하위 25% 속도가 정지 노이즈 상위 95%보다 1.5배 이상 커야 합니다.
- 수평·수직 손바닥 표본이 각각 20개 이상이어야 합니다.
- HOVER 재현율 0.90 이상, 수직 손바닥 오검출률 0.10 이하여야 합니다.
- 실패 시 `runtime_config.json`은 변경하지 않습니다.

## 하드웨어 항목 기록 원칙

`hardware_validation.json`의 항목은 단순히 코드가 존재한다고 `true`로 바꾸지 않습니다. 실제 시험 날짜, 배터리, 공간, 결과를 별도 로그에 기록한 뒤 변경합니다.

시험 순서는 다음과 같습니다.

1. SDK 연결 및 배터리 조회
2. 프로펠러 미작동 상태 RC 통신 확인
3. 저고도 START-HOVER-LAND
4. 손 상실 HOVER
5. 손 상실 자동 LAND
6. 워치독 LAND
7. H/L/Q 긴급 키
8. 11개 명령 개별 저고도 시험
