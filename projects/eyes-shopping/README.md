# EYES — 시각장애인 상품 구매 보조

상품을 촬영해 제품을 찾고 표시정보를 사용자의 알레르기와 기피 성분에 대조하여 한국어 음성으로 안내하는 웹서비스입니다. 초기 OCR 개념 검증 예제를 확장한 실제 서비스 코드입니다.

## 빠른 실행

**Python 3.12**를 설치한 뒤 이 저장소를 내려받습니다. 기본 실행은 API 키나 OCR 모델 없이 이용하는 공개 예시 모드입니다.

```sh
git clone https://github.com/hye-one-05/project-portfolio.git
cd project-portfolio/projects/eyes-shopping
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

macOS 또는 Ubuntu:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

실행기가 출력한 `http://127.0.0.1:포트번호`를 Chrome 또는 Edge에서 엽니다. 사용 중인 서버는 종료하지 않습니다. 기본 설치는 웹 실행에 필요한 경량 패키지만 설치하며 Node.js는 서비스 실행에 필요하지 않습니다.

## 교수님 확인 순서

1. **화면 중심 이용** 또는 **음성 중심 이용**을 선택합니다.
2. **로그인 없이 이용**으로 시작하거나 본인의 새 계정을 만듭니다.
3. 알레르기에 **우유**를 선택하고 저장합니다.
4. **예시 상품으로 체험**에서 상품을 선택합니다.
   - **단백질바 저당:** 저장된 실제 표시 추출값을 현재 프로필과 대조합니다.
   - **꼬북칩:** 당류 기준을 등록했을 때 정보 부족과 영양성분표 재촬영 안내를 확인합니다.
   - **도도한나쵸 치즈맛:** 사용자가 직접 고른 DB 기록으로 개인별 주의사항을 확인합니다.
5. 프로필의 알레르기를 바꾸거나 당류 기준을 설정한 뒤 같은 예시를 다시 실행해 안내 차이를 확인합니다.

**공개 예시는 저장된 추출결과와 DB의 재생입니다. 새 사진의 자동 인식이나 새 VLM 추론 결과로 표시하지 않습니다.** 원본 제조사 사진의 재배포 권한은 확인되지 않아 배포하지 않았으며 자체 문장 카드와 원문 출처를 제공합니다. 근거 대조와 개인화 문장은 실제 서비스 함수를 매번 실행해 생성합니다.

음성 출력은 브라우저와 운영체제의 한국어 음성 합성을 사용합니다. 화면 버튼을 한 번 눌러 음성 재생을 허용합니다. 마이크는 프로필의 **말하기 시작**에서만 사용하며 브라우저 음성 인식을 지원하지 않는 환경에서는 직접 선택할 수 있습니다.

## 카메라와 새 사진 분석

실제 카메라와 사진 업로드 경로도 포함되어 있습니다. 새 사진 OCR에는 CPU용 PaddleOCR와 공개 OCR 모델이 필요합니다. 인터넷이 연결된 Windows에서는 다음을 실행합니다.

```powershell
.\setup.ps1 -WithOCR
```

스크립트 실행이 제한된 환경이나 macOS/Ubuntu에서는 프로젝트 가상환경 Python으로 직접 준비할 수 있습니다.

```sh
python -m pip install -r requirements-lock.txt
python scripts/prepare_ocr.py
python run.py --live
```

위 `python`은 가상환경 Python을 뜻합니다. OCR 준비는 공개 모델 파일을 다운로드하며 Gemini 호출은 수행하지 않습니다. 실제 사진에서 상품이 확인되면 로컬 DB를 조회합니다. 새로운 VLM 표시 분석에는 **실행하는 사람 본인의 Gemini API 키와 Free 요금제 확인**이 별도로 필요합니다.

Windows 키 설정:

```powershell
.\scripts\set_api_key.ps1
.\.venv\Scripts\python.exe scripts/configure_free_mode.py --confirm-free
.\.venv\Scripts\python.exe run.py --live
```

`--confirm-free`는 Google AI Studio에서 해당 키의 프로젝트가 Free임을 직접 확인한 뒤 실행합니다. macOS/Ubuntu에서는 서버 환경변수 `GEMINI_API_KEY`를 설정한 뒤 같은 확인 명령을 실행합니다. 키를 코드나 커밋에 적지 않습니다. 유료 자동 전환은 없으며 앱의 UTC 하루 20회 시도 상한을 유지합니다.

포함된 605개 상품 DB 조회에는 HACCP 키가 필요하지 않습니다. 공공데이터를 새로 수집하거나 갱신할 때만 본인의 키를 사용합니다. [데이터 범위와 출처](data/products/README.md)를 확인해 주세요.

카메라와 마이크는 localhost에서 브라우저 권한을 허용해야 합니다. GitHub 저장소 링크는 Python 서버의 호스팅 주소가 아니므로 실행기를 켠 뒤 로컬 주소에 접속합니다.

## 구현과 기술

- 비로그인 세션과 회원가입 및 로그인과 프로필 저장
- 음성 중심 이용과 화면 중심 이용 및 큰 버튼과 고대비와 글자 확대
- 카메라와 사진 업로드 및 촬영 품질 안내
- 상품 DB 우선 조회와 유사 후보의 사용자 확인
- 표시 추출과 근거 검증 및 규칙 기반 개인화
- 한국어 음성 안내와 다시 듣기 및 추가 촬영
- 상품 DB와 회원과 분석 집계를 관리하는 관리자 화면

| 구분 | 기술 |
|---|---|
| 화면 | HTML, CSS, JavaScript, 카메라 API, Web Speech |
| 서버 | Python 3.12, FastAPI, Pydantic |
| 새 사진 OCR | PaddleOCR PP-OCRv5, CPU |
| 표시정보 VLM | Gemini 3.1 Flash-Lite, 외부 API |
| 개인화 | JSON 상품 DB, Python 근거 검증과 규칙 |
| 계정 | SQLite, 비밀번호 해시와 세션 쿠키 |

VLM의 별도 학습이나 파인튜닝은 수행하지 않았습니다. 최종 안내문장은 확인된 정보를 규칙 템플릿으로 조합합니다. 관리자는 본인의 새 계정에 `python scripts/manage_admin.py 본인아이디`로 권한을 부여한 뒤 `/admin`에서 확인합니다.

## 평가와 한계

상품 DB 605개는 조회 자료이며 605개 상품 전체의 인식 성능을 검증했다는 뜻은 아닙니다.

| 개발 평가 | 결과 |
|---|---|
| 새 앞면 사진 60종 | 정답 후보 또는 확정 포함 37/60, 자동 확정 1/60, 잘못된 자동 확정 0건 |
| 처리시간 | 평균 16.98초 → 15.70초, 중앙값 11.62초 → 10.04초 |
| 표시 사진 10장 | OCR+규칙과 OCR+VLM+규칙 모두 알레르기 상태 27/29, 함유와 혼입 정보 전달 16/18 |

시간은 부하를 통제하지 못한 관측값입니다. 표시 참조는 기존 출력을 본 AI의 검수본으로 독립적인 사람 정답과 구분합니다. 이번 표본에서는 VLM의 추가 성능 이점을 확인하지 못했습니다. 실제 시각장애인 사용성은 후속 검증 과제입니다.

확인되지 않은 성분을 안전이나 무함유로 단정하지 않습니다. DB 조회일과 포장 변경 시점은 다를 수 있으므로 현재 포장의 표시를 우선 확인합니다.

## 테스트와 파일

프로젝트 폴더에서 실행합니다. 공개 배포본의 테스트는 개인 계정이나 개발자의 원본 캐시를 사용하지 않습니다.

```sh
python -m unittest discover -s tests
python run.py --check
```

선택적인 브라우저 검사는 Node.js 설치 후 실행합니다.

```sh
npm ci
npx playwright install chromium
npm test
```

`.local`, `.venv`, 계정 DB와 키 및 모델은 Git에 포함하지 않습니다. `src/demo.py`와 `examples/readings.json`은 이전 개념 검증 예시이며 현재 서비스는 **`run.py`**로 실행합니다.
