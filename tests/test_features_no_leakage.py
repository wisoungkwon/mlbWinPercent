"""특징 누출 테스트."""
import numpy as np
import pandas as pd

from features.build import build_features


def make_games(n_days=80, seed=1):
    rng = np.random.default_rng(seed)
    teams = list("ABCDEF")
    pitchers = {t: [f"{t}{i}" for i in range(5)] for t in teams}
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2021-04-01") + pd.Timedelta(days=d)
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            hs, as_ = rng.integers(0, 10, 2)
            rows.append(dict(date=day, completed_date=day, season=2021 + (d >= 50),
                             home_franchise=h, away_franchise=a, home_score=hs, away_score=as_,
                             home_starter=pitchers[h][d % 5], away_starter=pitchers[a][d % 5],
                             stadium=f"P{h}"))
    g = pd.DataFrame(rows)
    g.loc[7, "completed_date"] = g.loc[7, "date"] + pd.Timedelta(days=12)
    return g


def flip(g, mask):
    g = g.copy()
    g.loc[mask, ["home_score", "away_score"]] = g.loc[mask, ["away_score", "home_score"]].to_numpy() + [4, 0]
    return g


def test_future_scores_do_not_change_past_features():
    g = make_games()
    cut = g["date"].iloc[len(g) // 2]
    before = g["date"] <= cut
    a = build_features(g)[before]
    b = build_features(flip(g, g["completed_date"] >= cut))[before]
    pd.testing.assert_frame_equal(a, b)


def test_same_day_scores_not_used():
    g = make_games()
    same = g["date"] == g["date"].iloc[60]
    pd.testing.assert_frame_equal(build_features(g)[same], build_features(flip(g, same))[same])


def test_suspended_game_used_only_after_completion():
    g = make_games()
    k = 7
    early = (g["date"] > g.loc[k, "date"]) & (g["date"] <= g.loc[k, "completed_date"])
    later = g["date"] > g.loc[k, "completed_date"]
    one = pd.Series(False, index=g.index); one[k] = True
    a, b = build_features(g), build_features(flip(g, one))
    pd.testing.assert_frame_equal(a[early], b[early])
    assert not a[later].equals(b[later])


def test_scores_change_features_of_later_games():
    """테스트가 너무 느슨하지 않은지: 과거 점수를 바꾸면 이후 특징은 달라져야 한다."""
    g = make_games()
    early = g["date"] < g["date"].iloc[20]
    later = g["date"] > g["date"].iloc[40]
    a, b = build_features(g), build_features(flip(g, early))
    for col in ["elo_logit", "sp_ra_diff", "win10_diff", "season_rd_diff", "park_home_edge", "park_runs"]:
        assert not np.allclose(a.loc[later, col], b.loc[later, col]), col


def test_service_state_matches_evaluation_features():
    """서비스 경로(state_after → features)와 평가 경로(build_features)가 같은 값을 내야 한다."""
    from features.build import state_after

    g = make_games()
    day = g["date"].iloc[-1]
    today = g["date"] == day
    expected = build_features(g)[today]
    state = state_after(g[~today])
    for i, r in g[today].iterrows():
        got = state.features(r["date"].to_datetime64(), r["season"], r["home_franchise"], r["away_franchise"],
                             r["home_starter"], r["away_starter"], r["stadium"])
        for col, v in got.items():
            assert np.isclose(v, expected.loc[i, col]), col
