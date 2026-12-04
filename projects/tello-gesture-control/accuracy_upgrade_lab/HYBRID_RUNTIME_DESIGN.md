# Hybrid Runtime Design

## 목적

정적 자세 분류 정확도는 커스텀 모델로 높이고, 시간적 동작과 안전 제어는 검증 가능한 규칙으로 유지합니다. 학습 모델이 단독으로 이륙·착륙 또는 RC 명령을 실행하지 못하도록 합니다.

## 처리 파이프라인

```text
Capture thread (960×540)
→ latest-frame buffer (길이 1)
→ MediaPipe VIDEO/LIVE_STREAM inference (640×360)
→ custom static pose + confidence
→ temporal stabilizer
→ command state machine
→ safety gate
→ simulated RC / real RC
```

큐는 길이 1의 최신 프레임 방식으로 둡니다. 처리 지연이 생겼을 때 오래된 카메라 프레임을 순서대로 실행하면 사용자가 이미 취소한 동작이 늦게 적용될 수 있기 때문입니다.

## 모델 출력과 명령 분리

| 모델 출력 | 추가 조건 | 최종 명령 |
|---|---|---|
| `open_palm` | 지상, 2초 유지 | START |
| `open_palm` | 공중, 손 크기 속도 양수 | FORWARD |
| `open_palm` | 공중, 손 크기 속도 음수 | BACKWARD |
| `closed_fist` | 공중, 2초 유지, 회전 엄지 아님 | LAND |
| `hover_palm` | 3D 수평 점수 확인 | HOVER |
| `point_*` | 방향별 안정화 통과 | UP/DOWN/LEFT/RIGHT |
| `thumb_*` | 네 손가락 접힘 확인 | ROTATE_LEFT/RIGHT |
| `none` | 항상 | 새 명령 없음 |

## 안정화

- 최근 7프레임 중 5표를 기본값으로 사용
- START/LAND는 다수결 이후에도 2초 연속 유지
- 클래스별 score threshold 적용
  - `open_palm`, `closed_fist`: 0.80 이상부터 안전 명령 후보
  - 방향·회전: 0.65 이상
  - 기준 미만: `none`
- 이전 명령과 새 명령이 다르면 2프레임의 전환 확인 구간 적용
- HOVER는 즉시 적용할 수 있으나 이동 명령은 안정화 후 적용

## 전진·후진

정규화 손 크기의 로그값에 최근 0.8초 선형 회귀를 적용합니다.

```text
scale = 0.45×palm_width + 0.30×palm_height + 0.25×bbox_diagonal
velocity = slope(log(scale), time)
```

진입 임계값과 해제 임계값을 다르게 두는 hysteresis를 사용합니다.

- 진입: `|velocity| ≥ 0.13/s`
- 유지: `|velocity| ≥ 0.06/s`
- 반대 방향 또는 HOVER: latch 해제
- 손 추적 상실: 즉시 latch 해제

## 성능 향상

- 추론은 640×360을 기본으로 유지하고 표시는 960×540 사용
- MediaPipe VIDEO 추적을 사용해 매 프레임 palm detector 재실행 방지
- 캡처·추론·RC 송신을 분리하되 RC 안전 상태는 단일 소유 스레드에서 관리
- 최신 결과의 나이를 기록하고 200ms를 넘으면 이동 명령 폐기
- FPS보다 end-to-end latency와 p95 latency를 우선 관찰
- 낮은 FPS에서 BALANCED로만 낮추고 ECO는 실제 비행 자동 선택에서 제외

## 통합 단계

1. 새 모델로 오프라인 이미지 평가
2. 노트북 카메라 SIGNAL TEST
3. 가짜 Tello RC 회귀 테스트
4. 실제 Tello 연결, 모터 미동작 상태 통신 확인
5. 저고도 START-HOVER-LAND
6. 방향 명령을 한 종류씩 추가
7. 전체 11개 제스처 시험

기존 `gesture_recognizer.task`는 덮어쓰지 않습니다. 승인된 모델만 버전 이름으로 복사합니다.

```text
gesture_recognizer_custom_v001.task
```
## 모호한 분류 거부

클래스별 최소 score뿐 아니라 1위와 2위 score 차이도 확인한다. 기본 margin은 0.10이며 기준 미달 프레임은 `none`으로 투표한다. 이는 모양이 비슷한 LEFT/RIGHT 및 주먹/엄지 회전 사이의 순간 오작동을 줄이기 위한 조건이다.

## HOVER 우선순위

`hover_palm` 모델 클래스는 즉시 HOVER 후보가 된다. world landmark의 수평 점수만 사용하는 기하학적 HOVER는 안정화된 `open_palm`에만 적용한다. 따라서 수평으로 든 `closed_fist`가 LAND 유지 판정을 차단하지 않는다.
