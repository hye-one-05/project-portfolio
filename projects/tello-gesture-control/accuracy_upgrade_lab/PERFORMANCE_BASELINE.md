# Current Device Performance Baseline

- 측정일: 2026-08-07
- 모델: `models/gesture_recognizer.task`
- 모델 SHA-256 시작값: `97952348cf6a6a49`
- 입력: 합성 빈 프레임, profile별 30회, warm-up 5회

| 프로필 | 해상도 | p50 | p95 |
|---|---:|---:|---:|
| ECO | 320×180 | 9.46ms | 10.79ms |
| BALANCED | 480×270 | 9.29ms | 10.24ms |
| ACCURATE | 640×360 | 9.16ms | 10.31ms |

24 FPS에서 한 프레임은 41.67ms입니다. 표시·상태기계·RC 처리를 위해 20%를 남긴 추론 예산은 약 33.33ms이며, 빈 프레임 기준 세 프로필이 모두 이 범위 안에 들어왔습니다.

## 해석

- 빈 프레임에서는 해상도를 낮춰도 지연시간 차이가 거의 없습니다.
- MediaPipe 내부 모델 입력 크기가 고정되어 있어 외부 프레임 축소의 효과가 제한적일 가능성이 있습니다.
- 현재 PC에서는 계산량만을 이유로 ECO를 사용할 근거가 확인되지 않았습니다.
- 기존 정책처럼 ACCURATE 시작, 실제 손 추적 p95가 나쁠 때만 BALANCED 전환이 합리적입니다.
- 로그에서 `Custom gesture classifier is not defined`가 확인됐으므로 현재 `.task`는 커스텀 정적 자세 분류기를 포함하지 않습니다.

## 제한

이 결과는 손이 없는 프레임에서 측정한 계산 기준선입니다. 손이 검출되면 landmark와 gesture classification 경로가 추가되므로 최종 결론이 아닙니다.

다음 측정은 test 데이터에서 대표 손 이미지 최소 30장을 사용해야 합니다.

```powershell
python accuracy_upgrade_lab\profile_inference.py --image accuracy_upgrade_lab\dataset\prepared\test\open_palm\example.jpg
```

최종 성능 비교에서는 단일 이미지뿐 아니라 카메라 루프의 다음 항목을 함께 측정해야 합니다.

- capture-to-command 전체 지연시간
- 추론 결과 age p95
- 손 검출 중 FPS
- 프로필 전환 횟수
- RC 송신 주기 편차
