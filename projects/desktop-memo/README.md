# MY MEMO · 바탕 화면 메모와 디데이

**[Windows 앱 다운로드 (ZIP)](https://raw.githubusercontent.com/hye-one-05/project-portfolio/main/projects/desktop-memo/downloads/MY-MEMO-Windows.zip)**

바탕 화면에 메모를 붙이고 한 메모에서 여러 기념일까지 남은 날을 확인할 수 있는 Windows 앱입니다. 메모 관리 창에서 새 메모를 만들거나 기존 메모를 다시 열 수 있습니다.

## 실행 방법

1. 위 링크에서 ZIP을 내려받고 Windows 탐색기의 **모두 압축 풀기**로 문서 폴더처럼 파일을 저장할 수 있는 곳에 풉니다.
2. 압축을 푼 폴더에서 **`MY MEMO.vbs`** 를 더블클릭합니다. VBScript를 사용할 수 없는 PC에서는 **`MY MEMO.cmd`** 로 실행합니다.
3. 처음 열리는 **오늘의 메모**에 바로 입력하거나 메모 관리 창에서 새 메모를 만듭니다. 작성한 내용은 앱 폴더의 `data/memos.json`에 자동 저장됩니다.

앱은 Windows PowerShell 5.1과 WPF를 사용합니다. 다른 폴더로 옮길 때는 앱을 종료한 뒤 `data`를 포함한 폴더 전체를 옮기면 메모도 함께 이동합니다.

## 담당 범위

개인 프로젝트로 메모를 작성·관리하는 화면과 로컬 저장 기능을 개발했습니다. 메모 한 건에 여러 기념일을 등록하고, 이전 버전에서 저장한 일정도 읽을 수 있게 했습니다.

## 디데이 계산 확인

[날짜 계산 코드](src/Show-Dday.ps1)와 [가상 일정](examples/memos.json)으로 날짜 표시를 따로 확인할 수 있습니다. 프로젝트 폴더에서 PowerShell로 `.\src\Show-Dday.ps1`을 실행하면 일정 이틀 전은 `D-2`, 당일은 `D-Day`, 이틀이 지난 뒤에는 `D+2`로 표시됩니다.
