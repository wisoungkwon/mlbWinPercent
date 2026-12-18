# MLB 승패 예측

경기 전에 알 수 있는 정보만으로 MLB 홈팀의 승리 확률을 예측하는 학습용 프로젝트입니다.

- 데이터 누출 없이 평가하고, 기준모델(Elo)과 정직하게 비교하는 것을 목표로 합니다.
- 진행 상황과 규칙: [PROJECT.md](PROJECT.md)
- 실험 기록: [docs/experiments.md](docs/experiments.md)
- 데이터 이용 조건과 받는 방법: [docs/data-and-licenses.md](docs/data-and-licenses.md)

## 현재 결과 (검증 2024~2025년, 4,859경기)

| 모델 | 정확도 | Log Loss |
|---|---:|---:|
| 항상 홈팀 | 53.2% | 0.6911 |
| Elo | 56.2% | 0.6805 |
| 로지스틱 회귀 (Elo + 선발투수 + 최근 폼) | 56.4% | 0.6777 |

2026년 시험(2,429경기)에서는 Elo 0.6842, 최종 모델 0.6822로, 미리 정한 기준으로는 Elo와의 차이를 확인하지 못했다. 자세한 내용은 [docs/final-test-2026.md](docs/final-test-2026.md).

## 실행

```bash
# 1. Retrosheet 게임로그를 data/raw/retrosheet/에 넣는다(docs/data-and-licenses.md 참고)
python src/ingest/retrosheet.py      # 공통 형식으로 변환
python -m pytest tests               # 품질 검사와 누출 테스트
python src/models/run_baselines.py   # 기준모델
python src/models/compare_models.py  # 모델 비교(시계열 교차검증)
python src/models/validate.py        # 검증 기간 평가
python src/api/app.py                # 예측 화면: http://127.0.0.1:5000
python src/chatbot/db.py             # 챗봇용 기록 DB(SQLite)
python src/chatbot/agent.py "질문"    # 기록 챗봇(.env에 ANTHROPIC_API_KEY, GEMINI_API_KEY 필요)
```

필요한 패키지: pandas, numpy, scikit-learn, lightgbm, matplotlib, flask, anthropic, openai(Gemini 임베딩용), python-dotenv, pytest, jupyter

## 데이터 출처

원본 데이터는 저장소에 포함하지 않습니다.

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
