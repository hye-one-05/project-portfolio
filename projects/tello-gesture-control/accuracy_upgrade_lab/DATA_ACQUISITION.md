# 손 동작 데이터 확보 방안

## 프로젝트에 맞는 결론

한 가지 공개 데이터셋만으로 11개 명령을 만들지 않는다. 다음의 혼합 구성이 가장 안전하다.

| 데이터 | 확보 방법 | 사용 위치 |
|---|---|---|
| `open_palm`, `closed_fist`, `none` 보조 표본 | HaGRID의 `palm`, `fist`, `no_gesture` | train 전용 |
| `hover_palm`, 네 방향 검지, 두 방향 엄지 | 노트북 카메라 직접 촬영 | train/validation/test |
| FORWARD/BACKWARD | 개인 보정 영상의 손 크기 시계열 | 규칙 임계값 보정 |
| 실제 명령 반응 | 11개 명령 타임라인 기록 | 최종 시스템 평가 |

공개 이미지가 validation/test에 들어가면 웹 데이터에는 잘 맞지만 실제 노트북 카메라에서는 틀리는 모델을 선택할 수 있다. 따라서 공개 데이터는 `public_auxiliary`로 표시해 `prepare_dataset.py`가 항상 train에만 넣는다.

## 1. 직접 촬영 — 최우선

```powershell
python -m accuracy_upgrade_lab.collect_dataset --session user01_day01_normal
```

최소 세 세션, 권장 여덟 세션을 서로 다른 조명·배경·거리·손으로 촬영한다. 방향과 회전 클래스는 화면 좌표계 및 좌우 반전 정의가 이 프로젝트에 종속되므로 직접 촬영이 필요하다.

## 2. HaGRID 보조 데이터

공식 HaGRID 저장소는 33개 제스처와 `no_gesture`, 피험자 단위 split 정보를 제공한다. 전체 데이터는 매우 크며 `palm` 약 43GB, `fist` 약 42.3GB, `no_gesture` 약 494MB이므로 저장 공간을 먼저 확인한다.

- 공식 저장소: https://github.com/hukenovs/hagrid
- 논문: https://openaccess.thecvf.com/content/WACV2024/html/Kapitanov_HaGRID_--_HAnd_Gesture_Recognition_Image_Dataset_WACV_2024_paper.html
- 라이선스: 저장소가 안내하는 CC BY-SA 4.0 변형 조건을 원문에서 확인하고 출처·변경 사항을 보존한다.

압축 해제 결과에 `palm/`, `fist/`, `no_gesture/` 폴더가 있으면 다음처럼 일부만 가져온다.

```powershell
python -m accuracy_upgrade_lab.import_hagrid_subset --source .\datasets\hagrid_dataset --per-class 1000
python -m accuracy_upgrade_lab.prepare_dataset
python -m accuracy_upgrade_lab.audit_dataset
```

가져오기 도구는 원본 경로와 SHA-256을 `provenance.json`에 기록한다. 재실행 시 이전 보조 세션을 교체해 오래된 이미지가 남지 않는다.

## 3. 작은 비공식 미러

공식 클래스 압축 파일이 너무 크면 384px, 약 1GB 규모의 HaGRID 표본 미러가 존재한다. 다만 제3자가 만든 미러이므로 원본 출처, 라이선스, 파일 무결성을 별도로 확인한 뒤 동일한 가져오기 도구에 넣는다.

- https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p

미러의 자체 test/validation 결과를 프로젝트 성능 증거로 사용하지 않는다. 가져온 이미지는 모두 보조 train 데이터로만 취급한다.

## 사용하지 않는 데이터

- EgoGesture: 1인칭 RGB-D 동영상과 83개 동작으로 구성되어 현재 노트북 정면 카메라 및 라벨 체계와 차이가 크다.
- SHREC/DHG: 깊이 센서 또는 3D 관절 시퀀스 중심이라 일반 웹캠 기반 MediaPipe 이미지 학습에 직접 넣기 어렵다.
- `one`, `point` 공개 라벨: 손가락이 어느 화면 방향을 가리키는지 보장하지 않으므로 UP/DOWN/LEFT/RIGHT로 자동 변환하지 않는다.
- 좌우 반전 증강: LEFT/RIGHT 및 ROTATE_LEFT/RIGHT 라벨을 함께 뒤집지 않으면 정답이 반대로 바뀌므로 무조건 적용하지 않는다.

## 권장 데이터 비율

- 각 정적 명령: 직접 촬영 500~800장 이상
- `none`: 직접 촬영 1,000장 이상
- HaGRID 보조 표본: `open_palm`, `closed_fist`, `none` 각각 500~1,000장
- validation/test: 직접 촬영 데이터만 사용
- 공개 보조 데이터가 각 클래스 전체 train의 50%를 넘지 않게 시작

공개 데이터를 추가한 모델과 직접 촬영 데이터만 쓴 모델을 각각 학습하고 validation에서 비교한다. 공개 데이터를 넣었는데 실제 카메라 validation이 나빠지면 보조 데이터 비율을 줄이거나 제외한다.
