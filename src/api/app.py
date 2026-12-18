"""Flask 예측 API, 기록 챗봇 API와 화면.

실행: python src/api/app.py  → http://127.0.0.1:5000
챗봇은 .env에 ANTHROPIC_API_KEY(대화)와 GEMINI_API_KEY(문서 검색)가 있을 때만 켜진다.
"""
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from api.service import PredictError, Predictor, UNKNOWN_STARTER

STATIC = Path(__file__).resolve().parent / "static"
ATTRIBUTION = ('The information used here was obtained free of charge from and is copyrighted by Retrosheet. '
               'Interested parties may contact Retrosheet at "www.retrosheet.org".')
PERFORMANCE = {  # docs/experiments.md, docs/final-test-2026.md
    "validation": {"label": "검증 2024~2025년", "games": 4859, "model": {"accuracy": 0.564, "log_loss": 0.6777},
                   "elo": {"accuracy": 0.562, "log_loss": 0.6805}, "home": {"accuracy": 0.532, "log_loss": 0.6911}},
    "test": {"label": "시험 2026년", "games": 2429, "model": {"accuracy": 0.558, "log_loss": 0.6822},
             "elo": {"accuracy": 0.556, "log_loss": 0.6842}, "home": {"accuracy": 0.529, "log_loss": 0.6915}},
    "verdict": "2026년 시험에서 Elo와의 차이는 통계적으로 확인되지 않았다(Log Loss 차이 -0.0020, 95% 구간 -0.0047~+0.0008).",
}


MAX_QUESTION_CHARS = 500
CHAT_PER_MINUTE = 20      # 비용 안전장치: 서버 전체에서 분당 질문 수
TRACE_ROWS = 20           # 화면에 보여 줄 조회 결과 행 수


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute, self.calls, self.lock = per_minute, deque(), threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self.lock:
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= self.per_minute:
                return False
            self.calls.append(now)
            return True


def _trace_for_view(trace: list) -> list:
    """화면용 도구 기록. 조회 결과가 길면 앞부분만 보낸다."""
    out = []
    for t in trace:
        result = dict(t["result"])
        if "rows" in result:
            result["total_rows"] = len(result["rows"])
            result["rows"] = result["rows"][:TRACE_ROWS]
        if "results" in result:  # 문서 검색: 출처만
            result = {"sources": [x["source"] for x in result["results"]]}
        out.append({"tool": t["tool"], "args": t["args"], "result": result})
    return out


def create_app(predictor: Predictor, chat=None) -> Flask:
    """chat: 질문(str)을 받아 ChatResult를 돌려주는 함수. None이면 챗봇을 끈다."""
    limiter = RateLimiter(CHAT_PER_MINUTE)
    app = Flask(__name__, static_folder=None)
    app.json.ensure_ascii = False

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/api/teams")
    def teams():
        return jsonify({"season": predictor.season, "as_of": str(predictor.as_of.date()),
                        "teams": predictor.team_list(), "unknown_starter": UNKNOWN_STARTER})

    @app.get("/api/model")
    def model_info():
        return jsonify({"performance": PERFORMANCE, "train_games": predictor.train_games,
                        "train_seasons": f"2011~{predictor.last_season}", "attribution": ATTRIBUTION})

    @app.post("/predict")
    @app.post("/api/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON 본문이 필요합니다."}), 400
        try:
            r = predictor.predict(body.get("home_team"), body.get("away_team"),
                                  body.get("home_starter", UNKNOWN_STARTER), body.get("away_starter", UNKNOWN_STARTER))
        except PredictError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"season": predictor.season, "home_win_prob": round(r.home_win_prob, 4),
                        "elo_prob": round(r.elo_prob, 4),
                        "reasons": [{**x, "effect": round(x["effect"], 4)} for x in r.reasons],
                        "facts": {**r.facts, "baseline": round(r.facts["baseline"], 4)}})

    @app.get("/api/chat/status")
    def chat_status():
        return jsonify({"enabled": chat is not None, "max_chars": MAX_QUESTION_CHARS})

    @app.post("/api/chat")
    def chat_api():
        if chat is None:
            return jsonify({"error": "챗봇이 꺼져 있습니다. .env에 ANTHROPIC_API_KEY와 GEMINI_API_KEY를 넣고 서버를 다시 켜세요."}), 503
        body = request.get_json(silent=True)
        question = body.get("question") if isinstance(body, dict) else None
        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "질문을 입력하세요."}), 400
        if len(question) > MAX_QUESTION_CHARS:
            return jsonify({"error": f"질문은 {MAX_QUESTION_CHARS}자까지 입력할 수 있습니다."}), 400
        if not limiter.allow():
            return jsonify({"error": "질문이 너무 많습니다. 1분 뒤 다시 시도하세요."}), 429
        r = chat(question.strip())
        return jsonify({"answer": r.answer, "error": r.error, "seconds": round(r.seconds, 1),
                        "trace": _trace_for_view(r.trace)})

    return app


def load_chat(predictor: Predictor):
    """키가 있으면 챗봇 함수를, 없으면 None을 돌려준다. 예측 모델은 화면과 같은 것을 쓴다."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("GEMINI_API_KEY")):
        return None
    from chatbot.agent import ask
    from chatbot.rag import DocIndex
    from chatbot.tools import Tools
    tools = Tools(lambda: predictor, DocIndex)
    return lambda question: ask(question, tools)


def load_predictor() -> Predictor:
    from ingest.retrosheet import load_raw, to_common
    # 최종 평가가 끝났으므로 서비스는 2026년까지 모든 데이터를 쓴다.
    return Predictor(to_common(load_raw(last_season=2026)))


if __name__ == "__main__":
    print("데이터와 모델을 준비하는 중입니다(약 20초)...")
    predictor = load_predictor()
    chat = load_chat(predictor)
    print("챗봇:", "켜짐" if chat else "꺼짐(.env에 ANTHROPIC_API_KEY, GEMINI_API_KEY 필요)")
    create_app(predictor, chat).run(host="127.0.0.1", port=5000, debug=False, threaded=True)
