# 익숙한 냄새와 쾌적성

## 프로젝트 개요

같은 사람이 평소보다 더 익숙하다고 평가한 냄새에 더 높은 쾌적성 점수를 주는지 분석한 학술제 연구입니다. 1,094명이 냄새 73종에 남긴 평가 10,805건을 분석했습니다. 데이터는 Bierling 등(2025)이 공개한 후각 평가 자료(CC BY 4.0)입니다. [데이터와 변수 설명](https://doi.org/10.5281/zenodo.15657278) · [원 논문](https://doi.org/10.1038/s41597-025-04644-2)

## 담당 범위

Python으로 점수의 결측과 중복을 점검하고, 익숙함을 개인 평균과 그 평균에서 벗어난 정도로 나눴습니다. R의 혼합모형으로 사람과 냄새 사이의 차이를 반영했습니다. 음식이 연상되는 냄새를 어떻게 정의하느냐에 따라 추정값이 달라지는지도 비교했습니다. [주 모형 설계](docs/model_specification.md) · [분석 코드](src/)

## 실행 또는 확인 방법

Windows PowerShell에서 이 폴더를 엽니다. 분석 환경은 Python 3.12, R 4.5.0, R 패키지 `lme4`와 `jsonlite`입니다. `Rscript`를 PATH에 추가하거나 `RSCRIPT` 환경 변수에 실행 파일 경로를 지정합니다.

```powershell
py -3.12 -m venv .venv
$analysisPython = '.\.venv\Scripts\python.exe'
& $analysisPython -m pip install -r requirements.txt

.\run_preparation.ps1 -Python $analysisPython
.\run_analysis.ps1 -Python $analysisPython
```

첫 단계에서 Zenodo에 공개된 지정 버전의 파일을 내려받아 체크섬을 확인합니다. 두 번째 단계에서 주 모형을 적합해 `results/reports/analysis_results.md`에 보고서를 만듭니다. 확장 분석을 실행하려면 이어서 아래 명령을 순서대로 실행합니다.

```powershell
.\run_deepening.ps1 -Python $analysisPython
.\run_food_association.ps1 -Python $analysisPython
.\run_food_definition_sensitivity.ps1 -Python $analysisPython
```

## 검증과 한계

주 모형에서 같은 사람의 익숙함 점수가 10점 높을 때 쾌적성은 평균 4.14점 높았습니다(95% 신뢰구간 3.95~4.34점). 같은 사람이 남긴 응답을 하나의 검증 묶음에 넣어 새 참여자에 대한 예측 오차도 점검했습니다. 관찰 자료에서 추정한 관련성이므로 냄새에 반복해서 노출되면 쾌적성이 높아진다는 인과 효과까지 판단하기는 어렵습니다.
