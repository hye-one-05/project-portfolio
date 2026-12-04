# Tello 손동작 제어

## 프로젝트 개요

노트북 웹캠 앞에서 손을 움직여 DJI Tello의 동작을 제어하는 연구실 프로젝트입니다. MediaPipe가 추출한 손 관절 21개의 위치와 프레임 사이의 손 크기 변화를 이용해 이동·회전·호버 등의 명령을 판정했습니다.

## 담당 범위

손동작을 명령으로 변환하는 로직과 드론에 명령을 전달하는 제어기를 나누었습니다. 웹캠만 연결해 판정 결과와 가상 기체 상태를 확인할 수 있게 했습니다. 실제 기체 제어에는 키보드 활성화, 이륙·착륙 자세 유지 시간, 손 추적 상실 시 정지·착륙 조건을 적용했습니다. 프레임 처리 속도에 맞춰 추론 해상도와 간격을 바꾸는 부분에는 Scale-Gest의 적응형 처리 아이디어를 참고했습니다. [Scale-Gest 논문](https://arxiv.org/abs/2605.12506)

## 실행 또는 확인 방법

아래 경로와 명령은 이 README가 있는 프로젝트 폴더 기준입니다. 기기와 카메라 없이 기존 명령 판정 테스트를 실행할 수 있습니다.

```powershell
python -m unittest discover -s accuracy_upgrade_lab -t . -p "test_*.py"
```

웹캠 신호 테스트는 Windows 64비트, Python 3.13 환경에서 실행합니다. 설치 후 Google의 제스처 인식 모델을 `models/gesture_recognizer.task`에 둡니다. [MediaPipe 모델 안내](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer#models)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task" -OutFile "models/gesture_recognizer.task"
.\.venv\Scripts\python.exe src/Tello_ScaleGest_Final_Control.py --mode signal-test
```

| 코드·노트북 | 확인할 내용 |
| --- | --- |
| [제어기](src/Tello_ScaleGest_Final_Control.py) · [손 관절 처리](src/gesture_control_common.py) | 손가락 방향과 손 크기 변화, 명령 안정화, 제어 상태 전환 |
| [명령 판정 평가](notebooks/Tello_Gesture_Recognition_Test.ipynb) | 웹캠 평가와 명령별 혼동행렬. 마지막 분석 셀에서 기존 집계 결과를 확인할 수 있습니다. |
| [손동작 제어](notebooks/Tello_ScaleGest_Final_Control.ipynb) · [SDK 연결 확인](notebooks/connection_test.ipynb) | 가상 기체 신호 테스트와 실제 기체를 위한 별도 연결 확인 |
| [모델 실험](accuracy_upgrade_lab/Accuracy_Upgrade_Workflow.ipynb) · [촬영](accuracy_upgrade_lab/collect_dataset.ipynb) · [학습](accuracy_upgrade_lab/train_custom_gesture_model.ipynb) | 별도 학습 환경에서 제스처 데이터 준비, 세션 단위 분할과 후보 모델 평가. [실험 폴더 안내](accuracy_upgrade_lab/README.md) |

## 검증과 한계

웹캠 평가에서 정답이 모두 `HOVER`였던 226개 표본 중 218개를 `HOVER`로, 8개를 `MOVE UP`으로 판정했습니다. 이 결과로 확인한 범위는 호버 자세 한 종류입니다. 전체 명령의 실제 비행 성능은 별도 평가가 필요합니다. [평가 혼동행렬](results/reference/gesture_confusion_matrix.csv)
