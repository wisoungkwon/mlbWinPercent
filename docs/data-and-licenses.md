# 데이터와 이용 조건

확인일: 2026-12-17

## 사용: MLB (Retrosheet 게임로그)

- 이용 조건: https://www.retrosheet.org/notice.txt
- 판매·재배포를 포함해 자유롭게 쓸 수 있다. 단, 데이터를 전달하거나 제품을 만들 때 아래 문구를 눈에 띄게 표시해야 한다.

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".

### 내려받는 방법

`robots.txt`가 `/gamelogs/`의 자동 접근을 막고 있다. **스크립트로 받지 않고 브라우저에서 직접 받는다.**

1. https://www.retrosheet.org/gamelogs/index.html 을 연다.
2. `gl2000_09.zip`, `gl2010_19.zip`, `gl2020_25.zip`을 받는다. 마지막 파일은 화면에 2020~2026으로 표시되지만 실제로는 2020~2025년만 들어 있다(2026-12-17 확인).
3. 압축을 풀지 않고 `data/raw/retrosheet/`에 넣는다.

2026년 파일은 최종 시험용이므로 5단계까지 받지 않는다. `gl1871_2026.zip`에도 2026년이 들어 있으니 쓰지 않는다.

### 공개 범위

- 코드, 실험 결과, 그래프: 출처 문구와 함께 공개한다.
- 원본 데이터: 재배포가 허용되지만 저장소에는 올리지 않고 받는 방법만 안내한다.
- 챗봇 평가 질문(`eval/chatbot_questions.json`)에는 Retrosheet 데이터로 계산한 정답 수치가 들어 있다. 저장소에 포함하며 README의 출처 문구가 함께 적용된다.

## 쓰지 않는 데이터: KBO

koreabaseball.com이 사전 승인 없는 자동 수집을 금지하므로 이 프로젝트에서 쓰지 않는다.
