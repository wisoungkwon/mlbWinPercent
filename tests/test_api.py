"""예측 API 테스트. 작은 가상 데이터로 서비스를 띄운다."""
import numpy as np
import pandas as pd
import pytest

from api.app import create_app
from api.service import Predictor


@pytest.fixture(scope="module")
def client():
    rng = np.random.default_rng(3)
    teams = ["BOS", "NYA", "TOR", "TBA", "BAL", "SEA"]
    rows = []
    for d in range(120):
        day = pd.Timestamp("2025-04-01") + pd.Timedelta(days=d)
        order = rng.permutation(teams)
        for n, (h, a) in enumerate(zip(order[::2], order[1::2])):
            hs, as_ = rng.integers(0, 10, 2)
            rows.append(dict(game_id=f"{h}{day:%Y%m%d}0", date=day, completed_date=day, season=2025 + (d >= 60),
                             game_seq="0", home_franchise=h, away_franchise=a, home_score=hs, away_score=as_,
                             is_tie=hs == as_, home_win=int(hs > as_), stadium=f"{h}01",
                             home_starter=f"{h}{d % 5}", home_starter_name=f"Pitcher {h}{d % 5}",
                             away_starter=f"{a}{d % 5}", away_starter_name=f"Pitcher {a}{d % 5}"))
    g = pd.DataFrame(rows)
    g["date"], g["completed_date"] = pd.to_datetime(g["date"]), pd.to_datetime(g["completed_date"])
    predictor = Predictor(g)
    app = create_app(predictor)
    app.predictor = predictor
    return app.test_client()


def test_teams(client):
    body = client.get("/api/teams").get_json()
    assert body["season"] == 2027
    assert len(body["teams"]) == 6
    assert body["teams"][0]["starters"]


def test_predict(client):
    r = client.post("/predict", json={"home_team": "BOS", "away_team": "NYA",
                                      "home_starter": "BOS1", "away_starter": "NYA2"})
    assert r.status_code == 200
    body = r.get_json()
    assert 0 < body["home_win_prob"] < 1
    assert [x["group"] for x in body["reasons"]] == ["elo", "starter", "form"]
    assert body["facts"]["home_starter"]["name"] == "Pitcher BOS1"


def test_unknown_starter_allowed(client):
    r = client.post("/api/predict", json={"home_team": "BOS", "away_team": "NYA",
                                          "home_starter": "unknown", "away_starter": "unknown"})
    assert r.status_code == 200
    assert r.get_json()["facts"]["home_starter"]["starts"] == 0


@pytest.mark.parametrize("body", [
    {"home_team": "BOS", "away_team": "BOS"},
    {"home_team": "XXX", "away_team": "NYA"},
    {"home_team": "BOS", "away_team": "NYA", "home_starter": "x" * 50},
])
def test_bad_requests(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_not_json(client):
    assert client.post("/predict", data="hello").status_code == 400


# ---------- 챗봇 API(실제 LLM 대신 가짜 함수로 시험) ----------
from api.app import CHAT_PER_MINUTE, MAX_QUESTION_CHARS
from chatbot.agent import ChatResult


@pytest.fixture()
def chat_client(client):
    calls = []

    def fake_chat(q):
        calls.append(q)
        rows = [[i, i * 2] for i in range(30)]
        return ChatResult("답변입니다.", [
            {"tool": "query_stats", "args": {"sql": "select 1"}, "result": {"columns": ["a", "b"], "rows": rows, "truncated": False}},
            {"tool": "search_docs", "args": {"query": "elo"}, "result": {"results": [{"source": "glossary.md · Elo 점수", "text": "긴 본문"}]}},
        ], 1.2)
    app = create_app(client.application.predictor, fake_chat)
    c = app.test_client()
    c.calls = calls
    return c


def test_chat_disabled(client):
    assert client.get("/api/chat/status").get_json()["enabled"] is False
    assert client.post("/api/chat", json={"question": "안녕"}).status_code == 503


def test_chat_answer_and_trace(chat_client):
    assert chat_client.get("/api/chat/status").get_json()["enabled"] is True
    body = chat_client.post("/api/chat", json={"question": "  2026년 최다승 팀은?  "}).get_json()
    assert body["answer"] == "답변입니다."
    assert chat_client.calls == ["2026년 최다승 팀은?"]
    sql, docs = body["trace"]
    assert sql["result"]["total_rows"] == 30 and len(sql["result"]["rows"]) == 20
    assert docs["result"] == {"sources": ["glossary.md · Elo 점수"]}  # 문서 본문은 보내지 않는다


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * (MAX_QUESTION_CHARS + 1)}, {"question": 3}])
def test_chat_bad_requests(chat_client, payload):
    assert chat_client.post("/api/chat", json=payload).status_code == 400
    assert chat_client.calls == []


def test_chat_rate_limit(chat_client):
    codes = [chat_client.post("/api/chat", json={"question": "q"}).status_code for _ in range(CHAT_PER_MINUTE + 2)]
    assert codes.count(200) == CHAT_PER_MINUTE and codes[-1] == 429
