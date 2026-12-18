"""누출 테스트: 미래 경기의 결과를 바꿔도 과거 경기의 예측은 변하지 않아야 한다."""
import numpy as np
import pandas as pd
import pytest

from models.baselines import EloParams, elo, win_pct


def make_games(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    teams = list("ABCDEF")
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2021-04-01") + pd.Timedelta(days=d)
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            hs, as_ = rng.integers(0, 10, 2)
            rows.append(dict(date=day, completed_date=day, season=day.year + (d >= 40),
                             home_franchise=h, away_franchise=a, home_score=hs, away_score=as_))
    g = pd.DataFrame(rows)
    # 중단됐다가 10일 뒤에 끝난 경기
    g.loc[5, "completed_date"] = g.loc[5, "date"] + pd.Timedelta(days=10)
    return g


MODELS = [win_pct, lambda g: elo(g, EloParams(k=20, home_adv=30, carry=0.5))]


@pytest.mark.parametrize("model", MODELS, ids=["win_pct", "elo"])
def test_future_scores_do_not_change_past(model):
    g = make_games()
    cut = g["date"].iloc[len(g) // 2]
    future = g["completed_date"] >= cut
    changed = g.copy()
    changed.loc[future, ["home_score", "away_score"]] = changed.loc[future, ["away_score", "home_score"]].to_numpy() + [5, 0]
    before = g["date"] <= cut
    np.testing.assert_array_equal(model(g)[before], model(changed)[before])


@pytest.mark.parametrize("model", MODELS, ids=["win_pct", "elo"])
def test_same_day_results_not_used(model):
    g = make_games()
    day = g["date"].iloc[30]
    changed = g.copy()
    same_day = g["date"] == day
    changed.loc[same_day, ["home_score", "away_score"]] = changed.loc[same_day, ["away_score", "home_score"]].to_numpy() + [3, 0]
    np.testing.assert_array_equal(model(g)[same_day], model(changed)[same_day])


def test_suspended_game_counts_only_after_completion():
    g = make_games()
    k = 5
    changed = g.copy()
    changed.loc[k, ["home_score", "away_score"]] = [g.loc[k, "away_score"] + 4, g.loc[k, "home_score"]]
    early = (g["date"] > g.loc[k, "date"]) & (g["date"] <= g.loc[k, "completed_date"])
    params = EloParams(k=20)
    np.testing.assert_array_equal(elo(g, params)[early], elo(changed, params)[early])
    later = g["date"] > g.loc[k, "completed_date"]
    assert not np.array_equal(elo(g, params)[later], elo(changed, params)[later])
