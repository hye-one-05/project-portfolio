# Tello Gesture Accuracy Upgrade Lab

기존 [제어 코드](../src)와 실제 비행 노트북을 수정하지 않고 정확도와 처리 성능을 실험하기 위한 독립 폴더입니다.

## 핵심 설계

현재 11개 명령을 하나의 이미지 분류 모델에 그대로 학습시키지 않습니다.

```text
노트북 카메라
→ MediaPipe 21개 손 관절 추출
→ 커스텀 정적 자세 분류기
→ 시간 안정화·상태기계·안전 규칙
→ 11개 Tello 명령
```

정적 모델이 담당하는 클래스는 다음 10개입니다.

| 학습 클래스 | 런타임 역할 |
|---|---|
| `open_palm` | START 후보 및 전진·후진 추적 활성화 |
| `closed_fist` | LAND 후보 |
| `hover_palm` | HOVER |
| `point_up` | UP |
| `point_down` | DOWN |
| `point_left` | LEFT |
| `point_right` | RIGHT |
| `thumb_left` | ROTATE_LEFT |
| `thumb_right` | ROTATE_RIGHT |
| `none` | 명령 없음·경계 자세·오인식 방지 |

FORWARD와 BACKWARD는 정지 이미지로 구분하지 않습니다. 기존처럼 최근 프레임의 정규화된 손 크기 변화 속도로 판정합니다. START와 LAND의 2초 유지, ARM, 손 추적 상실, 배터리 및 워치독 규칙도 모델 밖에 유지합니다.

분류 점수가 높더라도 1위와 2위 후보의 차이가 기본 `0.10` 미만이면 애매한 자세로 보고 투표에서 제외합니다. 기하학적 손바닥 수평 판정은 펼친 손 후보에만 적용하므로 수평으로 든 주먹이 LAND 대신 HOVER로 처리되지 않습니다.

## 폴더 구성

```text
accuracy_upgrade_lab/
├─ Accuracy_Upgrade_Workflow.ipynb
├─ config.json
├─ collect_dataset.py
├─ import_hagrid_subset.py
├─ DATA_ACQUISITION.md
├─ prepare_dataset.py
├─ train_custom_gesture_model.ipynb
├─ training_experiments.json
├─ benchmark_candidates.py
├─ select_model_candidate.py
├─ benchmark_model.py
├─ evaluate_predictions.py
├─ tune_thresholds.py
├─ runtime_config.json
├─ profile_inference.py
├─ audit_dataset.py
├─ record_motion_calibration.py
├─ tune_motion_parameters.py
├─ adaptive_runtime.py
├─ evaluate_command_timeline.py
├─ pipeline_status.py
├─ hardware_validation.json
├─ hybrid_core.py
├─ hybrid_signal_test.py
├─ hybrid_rc_adapter.py
├─ test_hybrid_core.py
├─ test_hybrid_rc_adapter.py
├─ HYBRID_RUNTIME_DESIGN.md
├─ EXPERIMENT_MATRIX.md
├─ requirements_training.txt
├─ dataset/
│  ├─ sessions/          # 촬영 원본
│  └─ prepared/          # 세션 단위 train/validation/test
└─ exported_model/       # 학습된 gesture_recognizer.task
```

## 권장 진행 순서

전체 과정을 한 파일에서 진행하려면 `Accuracy_Upgrade_Workflow.ipynb`을 사용합니다.

1. 인터넷 Wi-Fi 상태에서 학습 환경을 준비합니다.
2. `collect_dataset.py`로 사용자·날짜·조명 조건별 세션을 나눠 촬영합니다.
3. 최소 3명 또는 3개 이상의 독립 촬영 세션을 확보합니다.
4. `prepare_dataset.py`로 세션 단위 분할을 생성합니다.
5. 학습 노트북은 Google Colab 또는 별도 TensorFlow 환경에서 실행합니다.
6. 개인별 전후 이동 및 손바닥 수평 보정 데이터를 기록하고 임계값을 계산합니다.
7. 생성된 `.task` 모델을 테스트 화면에서 평가합니다.
8. START·LAND 오인식률이 기준을 만족한 뒤에만 기존 비행 코드 통합을 검토합니다.

하이브리드 코어 자동 검증:

```powershell
python -m unittest accuracy_upgrade_lab.test_hybrid_core -v
python -m unittest accuracy_upgrade_lab.test_hybrid_rc_adapter -v
```

커스텀 모델 또는 기존 모델로 드론 미연결 테스트:

```powershell
python -m accuracy_upgrade_lab.hybrid_signal_test
python -m accuracy_upgrade_lab.hybrid_signal_test --model accuracy_upgrade_lab\exported_model\gesture_recognizer.task
```

Validation split에서 임계값 자동 보정:

```powershell
python accuracy_upgrade_lab\benchmark_model.py --data accuracy_upgrade_lab\dataset\prepared\validation --output accuracy_upgrade_lab\validation_predictions.csv --score-threshold 0
python accuracy_upgrade_lab\tune_thresholds.py
```

임계값은 validation으로만 선택하고 test split은 최종 평가에만 사용합니다.
`tune_thresholds.py`는 기존 `runtime_config.json`을 병합 갱신하므로 개인 동작 보정값과 적응형 성능 설정을 보존합니다.

학습 노트북은 기본형·과적합 억제형·경량형 3개 후보를 같은 seed로 학습해 `experiments/`에 저장합니다. 후보 비교 역시 validation만 사용합니다.

```powershell
python -m accuracy_upgrade_lab.benchmark_candidates
python -m accuracy_upgrade_lab.select_model_candidate
python -m accuracy_upgrade_lab.select_model_candidate --promote
```

선택 순서는 START/LAND의 낮은 쪽 precision, 방향 macro F1, `none` recall, p95 지연시간입니다. 어느 후보도 모든 validation gate를 통과하지 못하면 모델을 승격하지 않습니다. 승격이 끝난 후에만 untouched test split을 한 번 사용해 최종 성능을 측정합니다.

개인별 전후 이동·HOVER 임계값 보정(드론 연결 없음):

```powershell
python -m accuracy_upgrade_lab.record_motion_calibration
python -m accuracy_upgrade_lab.tune_motion_parameters
python -m accuracy_upgrade_lab.tune_motion_parameters --apply
```

정지한 펼친 손, 전진 밀기, 후진 당기기, 수평 손바닥, 수직 손바닥을 각각 기록합니다. 보고서에서 두 gate가 모두 통과한 것을 확인한 뒤에만 `--apply`를 실행합니다. 실패하면 기존 기본값을 유지하므로 불완전한 보정값이 제어 설정에 들어가지 않습니다.

현재 장치의 해상도별 추론 지연시간 측정:

```powershell
python accuracy_upgrade_lab\profile_inference.py
python accuracy_upgrade_lab\profile_inference.py --image path\to\representative_hand.jpg
```

빈 프레임 결과는 계산 기준선일 뿐입니다. 최종 프로필 선택은 실제 손이 포함된 test 이미지로 다시 측정합니다.

학습 전 데이터 품질 검사:

```powershell
python accuracy_upgrade_lab\audit_dataset.py
```

수량, 세션 범위, 손상 이미지, 클래스 간 동일 파일, 조명·흐림 분포와 split 구성을 검사하며 모든 gate를 통과하기 전에는 학습하지 않습니다.

전체 준비 상태 확인:

```powershell
python -m accuracy_upgrade_lab.pipeline_status
```

소프트웨어 평가와 실제 하드웨어 검증이 모두 완료되기 전에는 개선 모델을 실제 비행 코드에 연결하지 않습니다.

## 적응형 성능 처리

테스트 화면은 ACCURATE(640×360, 매 프레임)로 시작합니다. 추론 지연시간 p95가 지속해서 높아지면 BALANCED(480×270, 2프레임마다)로 전환하고, 충분한 여유가 오래 유지될 때만 ACCURATE로 복귀합니다. 프로필 전환에는 서로 다른 하향·상향 기준을 사용해 빈번한 왕복 전환을 방지합니다. 건너뛴 프레임은 제스처 투표에 다시 넣지 않으므로 같은 예측이 중복 집계되지 않습니다.

## 전체 명령 타임라인 평가

테스트 화면에서 정답 명령을 키로 지정하면서 CSV를 바로 기록할 수 있습니다.

```powershell
python -m accuracy_upgrade_lab.hybrid_signal_test --timeline-log accuracy_upgrade_lab\command_timeline.csv
```

키는 `0=NONE`, `1=START`, `2=LAND`, `3=HOVER`, `W/S/A/D=UP/DOWN/LEFT/RIGHT`, `F/B=FORWARD/BACKWARD`, `Z/X=ROTATE_LEFT/ROTATE_RIGHT`입니다. 제스처를 시작하는 순간 해당 키를 누르고, 중립 구간에서는 `0`을 누릅니다. START와 LAND는 의도한 2초 유지시간까지 별도로 평가됩니다.

저장되는 CSV 형식은 다음과 같습니다.

```text
timestamp,expected_command,predicted_command
```

```powershell
python -m accuracy_upgrade_lab.evaluate_command_timeline --input accuracy_upgrade_lab\command_timeline.csv
```

평가기는 11개 명령별 precision·recall·F1, 이동 명령 전환 응답시간 p95, START/LAND 유지시간과 오작동 횟수를 계산합니다. START 또는 LAND 오작동이 한 번이라도 있거나 유지시간이 1.8~2.5초 범위를 벗어나면 실제 비행 통합 gate를 통과하지 않습니다.

## 데이터 수집 기준

공개 데이터와 직접 촬영을 결합하는 구체적인 기준은 `DATA_ACQUISITION.md`를 참고합니다. 공개 HaGRID 표본은 `palm→open_palm`, `fist→closed_fist`, `no_gesture→none`만 보조 train 데이터로 사용하며 validation/test에는 넣지 않습니다.

- 클래스당 시작 목표: 500장 이상
- `none`: 다른 클래스보다 1.5~2배 권장
- 동일 영상의 연속 프레임을 train/test에 나누지 않음
- 사용자 또는 촬영 세션 전체를 한 split에만 배정
- 왼손·오른손, 밝기, 배경, 거리, 손목 회전을 다양하게 포함
- `none`에는 빈 화면보다 실제 손의 애매한 자세와 전환 자세를 포함
- START와 LAND는 안전 명령이므로 정밀도(precision)를 우선 평가

## 통합 승인 기준

다음 조건을 모두 만족하기 전에는 실제 비행 모델을 교체하지 않습니다.

- START precision ≥ 0.98
- LAND precision ≥ 0.98
- 방향·회전 클래스 macro F1 ≥ 0.90
- `none` recall ≥ 0.90
- 노트북 CPU에서 추론 FPS ≥ 24
- 개인 전후 이동 분리 및 손바닥 수평 보정 gate 통과
- 손 추적 상실 안전 테스트 통과
- 가짜 Tello RC 매핑 회귀 테스트 통과

이 수치는 프로젝트의 안전 목적에 맞춘 초기 목표이며 실제 데이터 결과에 따라 조정합니다.
