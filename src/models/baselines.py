"""기준모델: 항상 홈팀, 그 시점까지 승률 비교, Elo.

모든 예측은 경기 시작일 이전에 끝난 경기(`completed_date < date`)만 사용한다.
같은 날 열린 경기, 더블헤더 1차전 결과도 쓰지 않는다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _in_time_order(games: pd.DataFrame):
    """(예측할 경기 순서, 결과가 반영되는 순서)를 위치 번호로 돌려준다."""
    starts = np.argsort(games["date"].to_numpy(), kind="stable")
    ends = np.argsort(games["completed_date"].to_numpy(), kind="stable")
    return starts, ends


def always_home(games: pd.DataFrame, home_rate: float) -> np.ndarray:
    """학습 기간의 홈 승률을 모든 경기에 똑같이 준다."""
    return np.full(len(games), home_rate)


def win_pct(games: pd.DataFrame) -> np.ndarray:
    """그 시즌 그 시점까지 승률이 높은 팀이 이긴다고 본다.

    확률 모델이 아니라 1(홈 승), 0(원정 승)을 돌려준다. 승률이 같으면 홈팀을 고른다.
    무승부는 승률 계산에서 뺀다.
    """
    date = games["date"].to_numpy()
    done = games["completed_date"].to_numpy()
    season = games["season"].to_numpy()
    home, away = games["home_franchise"].to_numpy(), games["away_franchise"].to_numpy()
    hs, as_ = games["home_score"].to_numpy(), games["away_score"].to_numpy()
    starts, ends = _in_time_order(games)

    record: dict = {}  # (season, team) -> [승, 패]
    pred = np.empty(len(games))
    j = 0
    for i in starts:
        while j < len(ends) and done[ends[j]] < date[i]:
            k = ends[j]
            if hs[k] != as_[k]:
                win, lose = (home[k], away[k]) if hs[k] > as_[k] else (away[k], home[k])
                record.setdefault((season[k], win), [0, 0])[0] += 1
                record.setdefault((season[k], lose), [0, 0])[1] += 1
            j += 1
        rate = lambda t: (lambda w, l: w / (w + l) if w + l else 0.5)(*record.get((season[i], t), [0, 0]))
        pred[i] = 1.0 if rate(home[i]) >= rate(away[i]) else 0.0
    return pred


@dataclass(frozen=True)
class EloParams:
    k: float = 4.0            # 한 경기 결과로 점수가 움직이는 크기
    home_adv: float = 20.0    # 홈팀에 더하는 점수
    carry: float = 0.7        # 시즌이 바뀔 때 평균과의 차이를 남기는 비율


class EloState:
    """Elo 점수 상태. 경기 결과를 하나씩 반영하고, 언제든 승리 확률을 물어볼 수 있다."""

    def __init__(self, params: EloParams = EloParams()):
        self.params = params
        self.rating: dict = {}
        self.rated_season: dict = {}  # 팀별로 마지막에 시즌 보정을 한 시즌

    def _rating(self, team, season) -> float:
        r = self.rating.get(team, 1500.0)
        last = self.rated_season.get(team)
        if last is not None and last < season:
            r = 1500.0 + (r - 1500.0) * self.params.carry ** (season - last)
        return r

    def _expect(self, rh, ra) -> float:
        return 1.0 / (1.0 + 10 ** (-(rh + self.params.home_adv - ra) / 400.0))

    def rating_of(self, team, season) -> float:
        """그 시즌 기준 Elo 점수(시즌 간 보정 포함). 상태를 바꾸지 않는다."""
        return self._rating(team, season)

    def predict(self, home, away, season) -> float:
        """홈팀 승리 확률. 상태를 바꾸지 않는다."""
        return self._expect(self._rating(home, season), self._rating(away, season))

    def update(self, home, away, season, home_score, away_score) -> None:
        """끝난 경기 결과를 반영한다. 무승부는 점수를 바꾸지 않는다."""
        if home_score == away_score:
            return
        rh, ra = self._rating(home, season), self._rating(away, season)
        delta = self.params.k * ((home_score > away_score) - self._expect(rh, ra))
        self.rating[home], self.rating[away] = rh + delta, ra - delta
        self.rated_season[home] = self.rated_season[away] = season


def elo(games: pd.DataFrame, params: EloParams = EloParams()) -> np.ndarray:
    """Elo 점수로 홈팀 승리 확률을 계산한다."""
    date = games["date"].to_numpy()
    done = games["completed_date"].to_numpy()
    season = games["season"].to_numpy()
    home, away = games["home_franchise"].to_numpy(), games["away_franchise"].to_numpy()
    hs, as_ = games["home_score"].to_numpy(), games["away_score"].to_numpy()
    starts, ends = _in_time_order(games)

    state = EloState(params)
    pred = np.empty(len(games))
    j = 0
    for i in starts:
        while j < len(ends) and done[ends[j]] < date[i]:
            k = ends[j]
            state.update(home[k], away[k], season[k], hs[k], as_[k])
            j += 1
        pred[i] = state.predict(home[i], away[i], season[i])
    return pred
