"""챗봇 도구 세 개. LLM은 이 도구로만 기록과 확률을 얻는다."""
import sqlite3
import time

from chatbot.db import read_only_connect

MAX_ROWS = 50
SQL_TIMEOUT_S = 3.0

SCHEMA_PROMPT = """SQLite 테이블:
- teams(code, name_en, name_ko, league): code 예) LAN=LA 다저스, NYA=뉴욕 양키스, BOS=보스턴 레드삭스, COL=콜로라도 로키스
- games(game_id, date 'YYYY-MM-DD', season 2000~2026, game_seq, home_team, away_team, home_score, away_score,
        is_tie 0/1, stadium, home_starter_id, home_starter, away_starter_id, away_starter)  -- 정규시즌만
  game_seq: 0 단일 경기, 1 더블헤더 1차전, 2 더블헤더 2차전. 더블헤더 횟수 = game_seq=2인 경기 수(한 번에 2경기)
- team_games(뷰): 경기마다 팀별 1행. game_id, date, season, team, opponent, is_home 0/1, runs_scored, runs_allowed,
        result 'W'/'L'/'T', starter_id, starter(그 팀 선발투수 이름)
팀 코드는 연고 이전 구단도 최신 코드로 통일되어 있다(MON→WAS, FLO→MIA, OAK→ATH)."""

TOOL_SPECS = [
    {"name": "query_stats",
     "description": "MLB 경기 기록 DB에 SQLite SELECT 문 하나를 실행한다. 최대 50행을 돌려준다.\n" + SCHEMA_PROMPT,
     "strict": True,
     "input_schema": {"type": "object", "additionalProperties": False,
                      "properties": {"sql": {"type": "string", "description": "SELECT 문 하나"}},
                      "required": ["sql"]}},
    {"name": "predict_game",
     "description": "예측 모델로 다음 시즌(2027) 경기의 홈팀 승리 확률과 근거를 계산한다. 확률은 반드시 이 도구로만 얻고, 답에는 home_win_pct 값을 그대로 쓴다.",
     "strict": True,
     "input_schema": {"type": "object", "additionalProperties": False, "properties": {
         "home_team": {"type": "string", "description": "홈팀 코드(예: LAN)"},
         "away_team": {"type": "string", "description": "원정팀 코드(예: COL)"},
         "home_starter": {"type": "string", "description": "홈팀 선발투수 이름(영문). 모르면 빈 문자열"},
         "away_starter": {"type": "string", "description": "원정팀 선발투수 이름(영문). 모르면 빈 문자열"}},
         "required": ["home_team", "away_team", "home_starter", "away_starter"]}},
    {"name": "search_docs",
     "description": "야구 용어, 평가 지표, 이 프로젝트의 예측 모델과 데이터 범위에 대한 설명 문서를 검색한다. 관련 조각 4개를 돌려준다.",
     "strict": True,
     "input_schema": {"type": "object", "additionalProperties": False, "properties": {
         "query": {"type": "string", "description": "사용자 질문의 핵심 내용을 줄이지 말고 그대로 담은 검색어(예: '이 예측 모델은 어떤 정보를 쓰나')"}},
         "required": ["query"]}},
]


def query_stats(sql: str) -> dict:
    sql = (sql or "").strip().rstrip(";")
    if not sql.lower().startswith(("select", "with")):
        return {"error": "SELECT 문만 실행할 수 있습니다."}
    con = read_only_connect()
    deadline = time.monotonic() + SQL_TIMEOUT_S
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        cols = [d[0] for d in cur.description]
    except sqlite3.Error as e:
        msg = "조회 시간이 3초를 넘어 중단했습니다." if "interrupt" in str(e).lower() else f"SQL 오류: {e}"
        return {"error": msg}
    finally:
        con.close()
    return {"columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]], "truncated": len(rows) > MAX_ROWS}


class Tools:
    def __init__(self, predictor_factory, doc_index_factory):
        self._predictor_factory, self._doc_factory = predictor_factory, doc_index_factory
        self._predictor = self._docs = None

    @property
    def predictor(self):
        if self._predictor is None:
            self._predictor = self._predictor_factory()
        return self._predictor

    @property
    def docs(self):
        if self._docs is None:
            self._docs = self._doc_factory()
        return self._docs

    def _starter_id(self, team, name):
        if not name or not name.strip():
            return "unknown", None
        for s in self.predictor.starters.get(team, []):
            if s["name"].lower() == name.strip().lower():
                return s["id"], s["name"]
        return "unknown", None

    def predict_game(self, home_team, away_team, home_starter=None, away_starter=None) -> dict:
        from api.service import PredictError
        home_team, away_team = (home_team or "").upper(), (away_team or "").upper()
        notes = []
        hid, hname = self._starter_id(home_team, home_starter)
        aid, aname = self._starter_id(away_team, away_starter)
        for given, found, team in ((home_starter, hname, home_team), (away_starter, aname, away_team)):
            if given and not found:
                notes.append(f"{given}은(는) {team}의 지난 시즌 선발 목록에 없어 '기록 없는 투수'로 계산했다.")
        try:
            r = self.predictor.predict(home_team, away_team, hid, aid)
        except PredictError as e:
            return {"error": str(e)}
        return {"season": self.predictor.season, "home_team": home_team, "away_team": away_team,
                # 답변과 화면이 같은 숫자를 쓰도록 반올림한 퍼센트 문자열을 함께 준다
                "home_win_pct": f"{r.home_win_prob * 100:.1f}", "elo_only_pct": f"{r.elo_prob * 100:.1f}",
                "home_win_prob": round(r.home_win_prob, 4), "elo_only_prob": round(r.elo_prob, 4),
                "reasons_pp": {x["label"]: round(x["effect"] * 100, 1) for x in r.reasons},
                "home_starter": r.facts["home_starter"], "away_starter": r.facts["away_starter"],
                "home_form": r.facts["home"], "away_form": r.facts["away"], "notes": notes}

    def search_docs(self, query: str) -> dict:
        return {"results": [{"source": x["source"], "text": x["text"]} for x in self.docs.search(query or "", k=4)]}

    def call(self, name: str, args: dict) -> dict:
        if name == "query_stats":
            return query_stats(args.get("sql", ""))
        if name == "predict_game":
            return self.predict_game(**{k: args.get(k) for k in ("home_team", "away_team", "home_starter", "away_starter")})
        if name == "search_docs":
            return self.search_docs(args.get("query", ""))
        return {"error": f"알 수 없는 도구: {name}"}
