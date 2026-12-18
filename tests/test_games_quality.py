"""변환된 경기 데이터의 품질 검사. 실행: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ingest.retrosheet import LAST_SEASON, RAW_DIR, load_raw, to_common

if not list(RAW_DIR.glob("gl*.zip")):
    pytest.skip("Retrosheet 원본이 없어 건너뜀", allow_module_level=True)


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def games(raw):
    return to_common(raw)


def test_no_rows_lost(raw, games):
    assert len(raw) == len(games)


def test_no_missing_values(games):
    assert not games.isna().any().any()
    assert not (games.select_dtypes(exclude="number").astype(str) == "").any().any()


def test_game_id_unique(games):
    assert games["game_id"].is_unique


def test_test_season_not_included(games):
    """최종 시험용 2026년이 섞이지 않아야 한다."""
    assert games["season"].max() == LAST_SEASON == 2025


def test_games_per_season(games):
    counts = games.groupby("season").size()
    assert list(counts.index) == list(range(2000, 2026))
    assert counts[2020] == 898  # 단축 시즌
    assert counts.drop(2020).between(2425, 2432).all()


def test_games_per_team(games):
    teams = pd.concat([games[["season", "home_team"]].set_axis(["season", "team"], axis=1),
                       games[["season", "away_team"]].set_axis(["season", "team"], axis=1)])
    counts = teams.groupby(["season", "team"]).size()
    assert (counts.groupby("season").size() == 30).all()
    assert counts.drop(2020, level="season").between(160, 163).all()


def test_30_franchises(games):
    assert games["home_franchise"].nunique() == 30
    assert (games["home_franchise"] != games["away_franchise"]).all()


def test_completed_on_or_after_start(games):
    assert (games["completed_date"] >= games["date"]).all()
    assert (games["completed_date"].dt.year == games["season"]).all()
    assert (games["completed_date"] > games["date"]).any()


def test_doubleheaders_are_paired(games):
    """1차전과 2차전은 홈팀이 같거나 대진이 같아야 한다.

    뉴욕 두 팀이 하루에 서로의 구장을 오간 경기(2000, 2003, 2008년)와
    클리블랜드가 하루에 두 팀을 상대한 경기(2000-09-25)가 실제로 있다.
    """
    dh = games[games["game_seq"] != "0"].copy()
    dh["matchup"] = ["-".join(sorted(t)) for t in zip(dh["home_team"], dh["away_team"])]

    def paired(key):
        return dh.groupby(["date", key])["game_seq"].transform(
            lambda s: "".join(sorted(s))) == "12"
    assert (paired("home_team") | paired("matchup")).all()


def test_line_score_matches_final_score(raw):
    """이닝별 점수의 합이 최종 점수와 같아야 한다(필드 10·11, 20·21)."""
    def total(line):
        parts = line.replace("(", " (").replace(")", ") ").split()
        return sum(int(p[1:-1]) if p[0] == "(" else sum(int(c) for c in p if c.isdigit())
                   for p in parts)
    assert (raw[19].map(total) == raw[9].astype(int)).all()
    assert (raw[20].map(total) == raw[10].astype(int)).all()
