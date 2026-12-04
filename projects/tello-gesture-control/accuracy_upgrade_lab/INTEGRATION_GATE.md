# Integration Gate: Hybrid Recognition to Tello RC

## 경계

`HybridCommandEngine`은 명령을 결정하지만 Tello를 호출하지 않습니다. `SafeRCAdapter`만 실제 backend 호출 권한을 갖습니다.

```text
custom model
→ HybridCommandEngine.Decision
→ SafeRCAdapter
→ djitellopy backend
```

## 독립 차단 조건

인식 모델이나 상태기계가 START를 반환해도 다음 조건을 모두 통과해야 이륙합니다.

- backend 연결 완료
- 배터리 20% 이상
- A 요청 후 5초 안에 Y 확인에 해당하는 arm 완료
- 아직 지상 상태
- `Decision.applied == true`

방향 명령은 다음 조건을 만족해야 전송됩니다.

- 어댑터가 실제 airborne 상태
- RC 매핑에 존재하는 명령
- HOVER 외에는 `Decision.applied == true`
- 이전 RC 전송 후 0.1초 이상

## 종료·오류 순서

```text
HOVER RC
→ LAND
→ backend.end()
```

## 실제 코드 통합 전 요구 증거

- `test_hybrid_core.py` 통과
- `test_hybrid_rc_adapter.py` 통과
- validation threshold safety gate 통과
- test 데이터 성능 gate 통과
- Fake backend 전체 RC 매핑 통과
- 실제 Tello 모터 미동작 연결 시험
- 저고도 START-HOVER-LAND 시험

이 파일의 존재만으로 실제 비행 통합을 승인하지 않습니다. 하드웨어 검증 결과를 별도로 기록해야 합니다.
