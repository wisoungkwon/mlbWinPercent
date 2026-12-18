"""챗봇이 조회하는 기록 DB(SQLite).

만들기: python src/chatbot/db.py → data/processed/stats.db
조회는 read_only_connect()로만 한다. 읽기 전용으로 열고, SELECT 외의 동작은 막는다.
"""
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DB_PATH = ROOT / "data" / "processed" / "stats.db"

AL = {"BAL", "BOS", "NYA", "TBA", "TOR", "CHA", "CLE", "DET", "KCA", "MIN", "HOU", "ATH", "ANA", "SEA", "TEX"}
KOREAN_NAMES = {
    "ANA": "LA 에인절스", "ARI": "애리조나 다이아몬드백스", "ATH": "애슬레틱스", "ATL": "애틀랜타 브레이브스",
    "BAL": "볼티모어 오리올스", "BOS": "보스턴 레드삭스", "CHA": "시카고 화이트삭스", "CHN": "시카고 컵스",
    "CIN": "신시내티 레즈", "CLE": "클리블랜드 가디언스", "COL": "콜로라도 로키스", "DET": "디트로이트 타이거스",
    "HOU": "휴스턴 애스트로스", "KCA": "캔자스시티 로열스", "LAN": "LA 다저스", "MIA": "마이애미 말린스",
    "MIL": "밀워키 브루어스", "MIN": "미네소타 트윈스", "NYA": "뉴욕 양키스", "NYN": "뉴욕 메츠",
    "PHI": "필라델피아 필리스", "PIT": "피츠버그 파이리츠", "SDN": "샌디에이고 파드리스",
    "SEA": "시애틀 매리너스", "SFN": "샌프란시스코 자이언츠", "SLN": "세인트루이스 카디널스",
    "TBA": "탬파베이 레이스", "TEX": "텍사스 레인저스", "TOR": "토론토 블루제이스", "WAS": "워싱턴 내셔널스",
}

SCHEMA = """
CREATE TABLE teams (
    code TEXT PRIMARY KEY,      -- 구단 코드(연고 이전한 구단은 최신 코드로 통일): LAN, NYA ...
    name_en TEXT NOT NULL,      -- Los Angeles Dodgers
    name_ko TEXT NOT NULL,      -- LA 다저스
    league TEXT NOT NULL        -- AL 또는 NL
);
CREATE TABLE games (
    game_id TEXT PRIMARY KEY,
    date TEXT NOT NULL,         -- 경기 시작일 YYYY-MM-DD
    season INTEGER NOT NULL,    -- 2000~2026, 정규시즌만
    game_seq INTEGER NOT NULL,  -- 0 단일 경기, 1·2 더블헤더 1·2차전
    home_team TEXT NOT NULL REFERENCES teams(code),
    away_team TEXT NOT NULL REFERENCES teams(code),
    home_score INTEGER NOT NULL,
    away_score INTEGER NOT NULL,
    is_tie INTEGER NOT NULL,    -- 무승부 1
    stadium TEXT NOT NULL,      -- 구장 코드
    home_starter_id TEXT, home_starter TEXT,  -- 선발투수 ID와 이름
    away_starter_id TEXT, away_starter TEXT
);
-- 팀 관점의 경기 기록: 경기마다 홈팀 1행, 원정팀 1행
CREATE VIEW team_games AS
SELECT game_id, date, season, home_team AS team, away_team AS opponent, 1 AS is_home,
       home_score AS runs_scored, away_score AS runs_allowed,
       CASE WHEN home_score > away_score THEN 'W' WHEN home_score < away_score THEN 'L' ELSE 'T' END AS result,
       home_starter_id AS starter_id, home_starter AS starter
FROM games
UNION ALL
SELECT game_id, date, season, away_team, home_team, 0, away_score, home_score,
       CASE WHEN away_score > home_score THEN 'W' WHEN away_score < home_score THEN 'L' ELSE 'T' END,
       away_starter_id, away_starter
FROM games;
"""


def build(db_path: Path = DB_PATH) -> None:
    from ingest.retrosheet import load_raw, to_common
    from api.service import TEAM_NAMES

    g = to_common(load_raw(last_season=2026))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO teams VALUES (?,?,?,?)",
                    [(c, TEAM_NAMES[c], KOREAN_NAMES[c], "AL" if c in AL else "NL") for c in sorted(TEAM_NAMES)])
    rows = zip(g["game_id"], g["date"].dt.strftime("%Y-%m-%d"), g["season"], g["game_seq"].astype(int),
               g["home_franchise"], g["away_franchise"], g["home_score"], g["away_score"], g["is_tie"].astype(int),
               g["stadium"], g["home_starter"], g["home_starter_name"], g["away_starter"], g["away_starter_name"])
    con.executemany("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [tuple(map(_py, r)) for r in rows])
    con.execute("CREATE INDEX games_season ON games(season)")
    con.commit()
    con.close()
    tmp.replace(db_path)
    print(f"{len(g):,}경기 저장: {db_path}")


def _py(v):
    return v.item() if hasattr(v, "item") else v


def _authorizer(action, *args):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def read_only_connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """읽기 전용 연결. 파일을 읽기 전용으로 열고, SELECT 외의 동작은 SQLite 단계에서 거부한다."""
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    con.set_authorizer(_authorizer)
    return con


if __name__ == "__main__":
    build()
