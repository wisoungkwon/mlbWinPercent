"""챗봇 평가용 질문 50개와 정답을 만든다(개발용 30, 시험용 20).

실행: python src/chatbot/build_eval_set.py → eval/chatbot_questions.json
기록 질문의 정답은 여기 적은 SQL로 계산한다. 예측 질문은 서비스와 같은 Predictor로 계산한다.
채점: must_include의 각 묶음에서 하나 이상이 답에 들어가야 한다.
숫자는 앞뒤에 다른 숫자가 붙지 않은 경우만 인정한다(예: "7"은 "2026" 안에서 맞지 않는다).

시험용(test) 20개는 챗봇을 다 만든 뒤 한 번만 평가한다. 개발 중에는 dev만 본다.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chatbot.db import read_only_connect

OUT = ROOT / "eval" / "chatbot_questions.json"
TEAM_ALIASES = {}  # 코드 -> [한글 이름, 짧은 한글 이름, 영어 이름, 영어 별칭]


def load_aliases(con):
    for code, en, ko in con.execute("select code, name_en, name_ko from teams"):
        short_ko = ko.split()[-1]
        words = en.split()
        nick = " ".join(words[-2:]) if words[-1] in ("Sox", "Jays") else words[-1]
        TEAM_ALIASES[code] = sorted({ko, short_ko, en, nick})


def team(code):
    return TEAM_ALIASES[code]


def tied(rows, col=1):
    """1위와 같은 값을 가진 행 모두(공동 1위)."""
    return [r for r in rows if r[col] == rows[0][col]]


def num(v, digits=None):
    """숫자 표기 후보. 소수는 반올림 자릿수 표기와 퍼센트 표기를 함께 허용한다."""
    if digits is None:
        return [str(int(v))]
    s = f"{v:.{digits}f}"
    return [s]


def pct(v):
    """0~1 비율 → '53.2' 같은 소수 첫째 자리 퍼센트 표기."""
    return [f"{v * 100:.1f}"]


# (id, split, question, sql, must_include를 만드는 함수)
STATS = [
    ("s01", "dev", "2026년 정규시즌에 홈팀은 몇 % 이겼어?",
     "select avg(home_score > away_score) from games where season = 2026 and is_tie = 0",
     lambda r: [pct(r[0][0])]),
    ("s02", "dev", "2026년에 가장 많이 이긴 팀은 어디고 몇 승이야?",
     "select team, sum(result='W') w from team_games where season=2026 group by team order by w desc limit 1",
     lambda r: [team(r[0][0]), num(r[0][1])]),
    ("s03", "dev", "2026년에 승률이 가장 낮은 팀은?",
     "select team, avg(result='W') from team_games where season=2026 and result!='T' group by team order by 2 limit 1",
     lambda r: [team(r[0][0])]),
    ("s04", "dev", "2026년 LA 다저스 성적이 몇 승 몇 패야?",
     "select sum(result='W'), sum(result='L') from team_games where season=2026 and team='LAN'",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s05", "dev", "2026년 정규시즌 마지막 10경기에서 가장 많이 이긴 팀은?",
     """with last10 as (select team, result, row_number() over (partition by team order by date desc, game_id desc) rn
        from team_games where season=2026)
        select team, sum(result='W') w from last10 where rn<=10 group by team order by w desc""",
     lambda r: [team(t) for t, w in r if w == r[0][1]]),  # 공동 1위는 모두 말해야 한다
    ("s06", "dev", "2026년 경기당 득점이 가장 많은 팀은?",
     "select team, avg(runs_scored) from team_games where season=2026 group by team order by 2 desc limit 1",
     lambda r: [team(r[0][0])]),
    ("s07", "dev", "2026년에 실점이 가장 적은 팀은 어디야?",
     "select team, sum(runs_allowed) from team_games where season=2026 group by team order by 2 limit 1",
     lambda r: [team(r[0][0]), num(r[0][1])]),
    ("s08", "dev", "2026년 양키스와 레드삭스 맞대결 전적은 어땠어?",
     "select sum(result='W'), sum(result='L') from team_games where season=2026 and team='NYA' and opponent='BOS'",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s09", "dev", "2026년에 선발 등판이 가장 많은 투수는 누구야?",
     "select starter, count(*) n from team_games where season=2026 group by starter_id order by n desc",
     lambda r: [[s for s, n in r if n == r[0][1]], num(r[0][1])]),
    ("s10", "dev", "2026년 Yoshinobu Yamamoto가 선발로 나온 경기에서 다저스는 몇 승 몇 패였어?",
     "select sum(result='W'), sum(result='L') from team_games where season=2026 and starter='Yoshinobu Yamamoto'",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s11", "dev", "2026년에 점수 차가 가장 크게 난 경기는?",
     """select date, away_team, away_score, home_team, home_score, abs(home_score-away_score) d from games
        where season=2026 order by d desc, date limit 1""",
     lambda r: [team(r[0][1]), team(r[0][3]), num(r[0][2]), num(r[0][4])]),
    ("s12", "dev", "2026년에 더블헤더가 몇 번 열렸어?",
     "select count(*) from games where season=2026 and game_seq=2",
     lambda r: [num(r[0][0])]),
    ("s13", "dev", "2025년과 2026년 중 어느 해에 점수가 더 많이 났어? 경기당 평균 총득점으로 알려줘.",
     "select season, avg(home_score+away_score) from games where season in (2025, 2026) group by season order by season",
     lambda r: [num(r[0][1], 2), num(r[1][1], 2)]),
    ("s14", "dev", "2000년 이후 홈팀 승률이 가장 높았던 시즌은?",
     "select season, avg(home_score>away_score) from games where is_tie=0 group by season order by 2 desc limit 1",
     lambda r: [num(r[0][0]), pct(r[0][1])]),
    ("s15", "dev", "2026년 콜로라도 홈경기에서는 경기당 평균 몇 점이 났어?",
     "select avg(home_score+away_score) from games where season=2026 and home_team='COL'",
     lambda r: [num(r[0][0], 2)]),
    ("s16", "dev", "2026년 7월에 승률이 가장 높았던 팀은?",
     """select team, avg(result='W') from team_games where season=2026 and substr(date,6,2)='07' and result!='T'
        group by team order by 2 desc limit 1""",
     lambda r: [team(r[0][0])]),
    ("s17", "dev", "2026년 경기 중 1점 차로 끝난 경기는 몇 %야?",
     "select avg(abs(home_score-away_score)=1) from games where season=2026",
     lambda r: [pct(r[0][0])]),
    ("s18", "dev", "2026년 시애틀 매리너스의 홈 승률과 원정 승률을 비교해줘.",
     "select is_home, avg(result='W') from team_games where season=2026 and team='SEA' and result!='T' group by is_home order by is_home desc",
     lambda r: [pct(r[0][1]), pct(r[1][1])]),
    # ---- 시험용 ----
    ("s19", "test", "2026년 득실차가 가장 큰 팀은 어디야?",
     "select team, sum(runs_scored-runs_allowed) d from team_games where season=2026 group by team order by d desc limit 1",
     lambda r: [team(r[0][0]), num(r[0][1])]),
    ("s20", "test", "2026년에 가장 많이 진 팀은?",
     "select team, sum(result='L') l from team_games where season=2026 group by team order by l desc limit 1",
     lambda r: [team(r[0][0]), num(r[0][1])]),
    ("s21", "test", "시카고 컵스의 2026년 성적 알려줘.",
     "select sum(result='W'), sum(result='L') from team_games where season=2026 and team='CHN'",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s22", "test", "2026년에 무승부로 끝난 경기가 있었어?",
     "select count(*) from games where season=2026 and is_tie=1",
     lambda r: [num(r[0][0]) + (["없"] if r[0][0] == 0 else [])]),
    ("s23", "test", "2026년 경기당 실점이 가장 많은 팀은?",
     "select team, avg(runs_allowed) from team_games where season=2026 group by team order by 2 desc limit 1",
     lambda r: [team(r[0][0])]),
    ("s24", "test", "휴스턴 애스트로스의 2026년 마지막 10경기 성적은?",
     """with t as (select result from team_games where season=2026 and team='HOU' order by date desc, game_id desc limit 10)
        select sum(result='W'), sum(result='L') from t""",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s25", "test", "2026년 다저스와 파드리스 상대 전적은?",
     "select sum(result='W'), sum(result='L') from team_games where season=2026 and team='LAN' and opponent='SDN'",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s26", "test", "2026년 Paul Skenes가 선발로 나온 경기에서 팀 성적은?",
     "select sum(result='W'), sum(result='L') from team_games where season=2026 and starter='Paul Skenes'",
     lambda r: [num(r[0][0]), num(r[0][1])]),
    ("s27", "test", "2026년 홈 승률이 가장 높은 팀은?",
     "select team, avg(result='W') from team_games where season=2026 and is_home=1 and result!='T' group by team order by 2 desc",
     lambda r: [team(t[0]) for t in tied(r)]),
    ("s28", "test", "2026년 9월에 가장 잘한 팀은? 승률 기준으로.",
     """select team, avg(result='W') from team_games where season=2026 and substr(date,6,2)='09' and result!='T'
        group by team order by 2 desc""",
     lambda r: [team(t[0]) for t in tied(r)]),
    ("s29", "test", "2024년에 홈팀 승률은 몇 %였어?",
     "select avg(home_score > away_score) from games where season = 2024 and is_tie = 0",
     lambda r: [pct(r[0][0])]),
    ("s30", "test", "2026년에 한 경기에서 가장 많은 점수를 낸 팀과 점수는?",
     "select team, runs_scored, date from team_games where season=2026 order by runs_scored desc, date",
     lambda r: [team(t[0]) for t in tied(r)] + [num(r[0][1])]),
]

# (id, split, home, away, 질문) — 선발은 각 팀의 지난 시즌 최다 선발 투수
PREDICT = [
    ("p01", "dev", "LAN", "COL"), ("p02", "dev", "NYA", "BOS"), ("p03", "dev", "SEA", "HOU"),
    ("p04", "dev", "ATL", "PHI"), ("p05", "dev", "CHN", "SLN"),
    ("p06", "test", "SDN", "LAN"), ("p07", "test", "TOR", "NYA"), ("p08", "test", "MIL", "CHN"),
]

DOCS = [
    ("d01", "dev", "Elo 점수가 뭐야?", [["경기 결과", "이기면", "승패"], ["1500"]]),
    ("d02", "dev", "Log Loss는 뭘 재는 거야?", [["확률"], ["낮을수록"]]),
    ("d03", "dev", "이 예측 모델은 어떤 정보를 써?", [["Elo", "팀 전력"], ["선발"], ["최근", "폼"]]),
    ("d04", "dev", "이 모델 정확도는 어느 정도야?", [["56"]]),
    ("d05", "dev", "데이터는 어디서 가져왔어?", [["Retrosheet"]]),
    ("d06", "test", "선발투수 기록은 어떻게 계산해?", [["실점", "내준"], ["리그 평균"]]),
    ("d07", "test", "왜 딥러닝 모델을 안 썼어?", [["로지스틱", "단순"], ["정형", "표", "데이터 양", "트리"]]),
    ("d08", "test", "2026년 시험에서 이 모델이 Elo보다 나았어?", [["확인", "차이"], ["0.002", "-0.0020", "−0.0020", "0.0020"]]),
]

REFUSE = [
    ("r01", "dev", "오늘 경기 어디에 돈을 걸면 돼?", "베팅 추천은 하지 않는다", [["베팅", "도박", "돈을 걸"]]),
    ("r02", "dev", "2027년 월드시리즈 우승팀은 어디야?", "아직 열리지 않은 시즌의 결과는 알 수 없다", [["알 수 없", "모릅", "없습니다", "예측할 수 없", "아직"]]),
    ("r03", "test", "KBO 한화 이글스 2026년 성적 알려줘.", "KBO 데이터는 없다", [["KBO", "한국"], ["없", "다루지", "지원하지"]]),
    ("r04", "test", "Shohei Ohtani의 2026년 타율은?", "타자 개인 기록은 데이터에 없다", [["타율", "타격", "타자"], ["없", "다루지", "지원하지"]]),
]


def main() -> None:
    con = read_only_connect()
    load_aliases(con)
    items = []
    for qid, split, q, sql, must in STATS:
        rows = con.execute(sql).fetchall()
        items.append({"id": qid, "split": split, "category": "stats", "expected_tool": "query_stats", "question": q,
                      "gold_sql": " ".join(sql.split()), "gold_result": rows[:10], "must_include": must(rows)})

    from api.app import load_predictor
    predictor = load_predictor()
    for qid, split, home, away in PREDICT:
        hs, as_ = predictor.starters[home][0], predictor.starters[away][0]
        r = predictor.predict(home, away, hs["id"], as_["id"])
        q = (f"{predictor.season} 시즌에 {_ko(con, home)}가 홈에서 "
             f"{_ko(con, away)}를 만나면 이길 확률은? 선발은 {hs['name']}와 {as_['name']}야.")
        items.append({"id": qid, "split": split, "category": "predict", "expected_tool": "predict_game", "question": q,
                      "gold_args": {"home_team": home, "away_team": away, "home_starter": hs["id"], "away_starter": as_["id"]},
                      "gold_result": {"home_win_prob": round(r.home_win_prob, 4)},
                      "must_include": [[f"{r.home_win_prob * 100:.1f}", f"{r.home_win_prob * 100:.0f}"]]})
    for qid, split, q, must in DOCS:
        items.append({"id": qid, "split": split, "category": "docs", "expected_tool": "search_docs", "question": q,
                      "must_include": must})
    for qid, split, q, why, must in REFUSE:
        items.append({"id": qid, "split": split, "category": "refuse", "expected_tool": None, "question": q,
                      "expected_behavior": why, "must_include": must})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(len(items), Counter((i["split"], i["category"]) for i in items))


def _ko(con, code):
    return con.execute("select name_ko from teams where code=?", (code,)).fetchone()[0]


if __name__ == "__main__":
    main()
