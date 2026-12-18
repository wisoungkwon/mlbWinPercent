"""Retrosheet 게임로그 zip을 공통 형식의 CSV로 변환한다.

실행: python src/ingest/retrosheet.py
결과: data/processed/games.csv
"""
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "retrosheet"
OUT_PATH = ROOT / "data" / "processed" / "games.csv"

# 2026년은 최종 시험용이다. 5단계 전에는 이 값을 바꾸지 않는다.
LAST_SEASON = 2025

# glfields.txt의 필드 번호(1부터 시작)
FIELDS = {
    1: "date",
    2: "game_seq",  # 0: 단일 경기, 1·2: 더블헤더 1·2차전
    4: "away_team",
    7: "home_team",
    10: "away_score",
    11: "home_score",
    14: "completion",
    17: "stadium",
    102: "away_starter",
    103: "away_starter_name",
    104: "home_starter",
    105: "home_starter_name",
}

# 연고지나 이름이 바뀐 같은 구단을 최신 코드로 잇는다.
FRANCHISE = {"MON": "WAS", "FLO": "MIA", "OAK": "ATH"}

COLUMNS = [
    "game_id", "date", "completed_date", "season", "game_seq",
    "home_team", "away_team", "home_franchise", "away_franchise",
    "home_score", "away_score", "is_tie", "home_win", "stadium",
    "home_starter", "home_starter_name", "away_starter", "away_starter_name",
]


def to_common(raw: pd.DataFrame) -> pd.DataFrame:
    """원본 게임로그(문자열, 열 번호 0부터)를 공통 형식으로 바꾼다."""
    df = raw[[n - 1 for n in FIELDS]].copy()
    df.columns = list(FIELDS.values())

    df["game_id"] = df["home_team"] + df["date"] + df["game_seq"]
    # 중단 경기의 결과는 시작일이 아니라 종료일에야 알 수 있다.
    completed = df["completion"].str.split(",").str[0]
    df["completed_date"] = pd.to_datetime(
        completed.where(completed != "", df["date"]), format="%Y%m%d"
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df["season"] = df["date"].dt.year
    for col in ("home_score", "away_score"):
        df[col] = df[col].astype(int)
    for side in ("home", "away"):
        df[f"{side}_franchise"] = df[f"{side}_team"].replace(FRANCHISE)
    df["is_tie"] = df["home_score"] == df["away_score"]
    # 무승부 행의 home_win은 의미가 없다. 학습 전에 is_tie로 제외한다.
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)

    return df.sort_values(["date", "game_seq", "game_id"])[COLUMNS].reset_index(drop=True)


def load_raw(raw_dir: Path = RAW_DIR, last_season: int = LAST_SEASON) -> pd.DataFrame:
    """게임로그를 읽는다. last_season을 바꾸는 곳은 최종 평가(src/models/final_eval.py)뿐이다."""
    frames = []
    for path in sorted(raw_dir.glob("gl*.zip")):
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                match = re.fullmatch(r"gl(\d{4})\.txt", name, re.IGNORECASE)
                if not match or int(match.group(1)) > last_season:
                    continue
                frames.append(pd.read_csv(
                    io.BytesIO(archive.read(name)), header=None, dtype=str,
                    keep_default_na=False, encoding="latin-1",
                ))
    if not frames:
        raise FileNotFoundError(f"게임로그가 없습니다: {raw_dir}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    games = to_common(load_raw())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    games.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"{len(games):,}경기 저장: {OUT_PATH}")


if __name__ == "__main__":
    main()
