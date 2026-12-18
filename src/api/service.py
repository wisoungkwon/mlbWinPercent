"""예측 서비스. 평가 때와 같은 특징 계산(FeatureState)과 최종 모델 정의(final_model)를 쓴다.

데이터의 마지막 시즌이 끝난 시점을 기준으로 **다음 시즌 경기**의 홈팀 승리 확률을 계산한다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from features.build import FEATURES, build_features, state_after
from models.final_model import FEATURE_COLUMNS, FEATURE_GROUPS, train

TEAM_NAMES = {
    "ANA": "Los Angeles Angels", "ARI": "Arizona Diamondbacks", "ATH": "Athletics", "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles", "BOS": "Boston Red Sox", "CHA": "Chicago White Sox", "CHN": "Chicago Cubs",
    "CIN": "Cincinnati Reds", "CLE": "Cleveland Guardians", "COL": "Colorado Rockies", "DET": "Detroit Tigers",
    "HOU": "Houston Astros", "KCA": "Kansas City Royals", "LAN": "Los Angeles Dodgers", "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers", "MIN": "Minnesota Twins", "NYA": "New York Yankees", "NYN": "New York Mets",
    "PHI": "Philadelphia Phillies", "PIT": "Pittsburgh Pirates", "SDN": "San Diego Padres",
    "SEA": "Seattle Mariners", "SFN": "San Francisco Giants", "SLN": "St. Louis Cardinals",
    "TBA": "Tampa Bay Rays", "TEX": "Texas Rangers", "TOR": "Toronto Blue Jays", "WAS": "Washington Nationals",
}
GROUP_LABELS = {"elo": "팀 전력(Elo)", "starter": "선발투수", "form": "최근 폼"}
UNKNOWN_STARTER = "unknown"


class PredictError(ValueError):
    """잘못된 요청. API는 400으로 돌려준다."""


@dataclass
class Prediction:
    home_win_prob: float
    elo_prob: float
    reasons: list
    facts: dict


class Predictor:
    def __init__(self, games: pd.DataFrame):
        games = games.sort_values(["date", "game_seq", "game_id"]).reset_index(drop=True)
        self.last_season = int(games["season"].max())
        self.season = self.last_season + 1
        self.as_of = games["completed_date"].max()
        self.date = np.datetime64(f"{self.season}-03-25")  # 다음 시즌 개막 무렵

        feats = build_features(games)
        self.model = train(games, feats, self.last_season)
        self.train_games = int((games["season"].between(2011, self.last_season) & ~games["is_tie"]).sum())
        self.state = state_after(games)

        last = games[games["season"] == self.last_season]
        self.stadium = last.groupby("home_franchise")["stadium"].agg(lambda s: s.iloc[-1]).to_dict()
        self.teams = sorted(set(last["home_franchise"]) | set(last["away_franchise"]))
        self.starters = self._starters(last)

    @staticmethod
    def _starters(last: pd.DataFrame) -> dict:
        """팀별로 지난 시즌 선발 등판이 많은 순서의 투수 목록."""
        h = last[["home_franchise", "home_starter", "home_starter_name"]]
        a = last[["away_franchise", "away_starter", "away_starter_name"]]
        both = pd.concat([h.set_axis(["team", "id", "name"], axis=1),
                          a.set_axis(["team", "id", "name"], axis=1)])
        out = {}
        for team, g in both.groupby("team"):
            cnt = g.groupby(["id", "name"]).size().reset_index(name="starts")
            out[team] = [{"id": r.id, "name": r.name, "starts": int(r.starts)}
                         for r in cnt.sort_values(["starts", "name"], ascending=[False, True]).itertuples()]
        return out

    # ---------- 화면용 정보 ----------
    def team_list(self) -> list:
        return [{"code": t, "name": TEAM_NAMES.get(t, t), "starters": self.starters.get(t, [])} for t in self.teams]

    # ---------- 예측 ----------
    def _check(self, home, away, home_starter, away_starter):
        for team in (home, away):
            if team not in self.teams:
                raise PredictError(f"알 수 없는 팀입니다: {team}")
        if home == away:
            raise PredictError("홈팀과 원정팀이 같습니다.")
        for sp in (home_starter, away_starter):
            if not isinstance(sp, str) or not 0 < len(sp) <= 20:
                raise PredictError("선발투수 값이 올바르지 않습니다.")

    def _prob(self, x: pd.DataFrame) -> float:
        return float(self.model.predict_proba(x[FEATURE_COLUMNS])[0, 1])

    def predict(self, home: str, away: str, home_starter: str, away_starter: str) -> Prediction:
        self._check(home, away, home_starter, away_starter)
        f = self.state.features(self.date, self.season, home, away, home_starter, away_starter,
                                self.stadium.get(home, ""))
        x = pd.DataFrame([f])[FEATURE_COLUMNS]
        p = self._prob(x)

        # 근거: 각 특징 묶음을 학습 데이터 평균값으로 바꿨을 때 확률이 얼마나 달라지는지
        scaler = self.model[0]
        mean = pd.Series(scaler.mean_, index=FEATURE_COLUMNS)
        reasons = []
        for group in FEATURE_GROUPS:
            neutral = x.copy()
            neutral[FEATURES[group]] = mean[FEATURES[group]].to_numpy()
            reasons.append({"group": group, "label": GROUP_LABELS[group], "effect": p - self._prob(neutral)})
        baseline = self._prob(pd.DataFrame([mean]))

        def starter_info(pid, team):
            ra, n = self.state.starter_record(pid, self.season)
            name = next((s["name"] for s in self.starters.get(team, []) if s["id"] == pid), None)
            return {"id": pid, "name": name or "기록 없는 투수", "starts": n, "runs_allowed": round(float(ra), 2)}

        def team_info(team):
            w10, rd10 = self.state.form(team, 10)
            w30, _ = self.state.form(team, 30)
            return {"code": team, "name": TEAM_NAMES.get(team, team), "last10_win": round(float(w10), 3),
                    "last10_run_diff": round(float(rd10), 2), "last30_win": round(float(w30), 3),
                    "elo": round(float(self.state.elo.rating_of(team, self.season)), 1)}

        facts = {"home": team_info(home), "away": team_info(away),
                 "home_starter": starter_info(home_starter, home), "away_starter": starter_info(away_starter, away),
                 "baseline": baseline}
        elo_p = 1 / (1 + np.exp(-f["elo_logit"]))
        return Prediction(p, float(elo_p), reasons, facts)
