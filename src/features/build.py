"""경기 전 특징 계산. 평가와 서비스가 FeatureState 하나를 같이 쓴다.

모든 특징은 그 경기의 시작일보다 앞서 **끝난** 경기(`completed_date < date`)로 계산한다.
일정 정보(휴식일, 연속 원정)는 경기 전에 공개되므로 이미 시작된 경기의 날짜를 쓴다.
"""
from collections import deque

import numpy as np
import pandas as pd

from models.baselines import EloParams, EloState

ELO_PARAMS = EloParams(k=5, home_adv=25, carry=0.7)  # 2단계에서 고른 값
SP_PRIOR = 10       # 선발 기록을 리그 평균 쪽으로 당기는 강도(가상 선발 수)
TEAM_PRIOR = 20     # 팀 시즌 득실차를 0 쪽으로 당기는 강도(가상 경기 수)
H2H_PRIOR = 10      # 상대 전적을 50% 쪽으로 당기는 강도
REST_CAP = 10       # 휴식일 상한
PARK_PRIOR = 300    # 구장 기록을 리그 평균 쪽으로 당기는 강도(가상 경기 수)
PARK_SEASONS = 3    # 구장 기록에 쓰는 시즌 수(이번 시즌 포함 이전 3시즌)

FEATURES = {
    "elo": ["elo_logit"],
    "starter": ["sp_ra_diff", "home_sp_starts", "away_sp_starts", "sp_rest_diff"],
    "form": ["win10_diff", "win30_diff", "rd10_diff", "rd30_diff", "season_rd_diff"],
    "schedule": ["rest_diff", "home_stand", "away_trip", "h2h"],
    "park": ["park_home_edge", "park_runs"],
}
ALL_COLUMNS = [c for cols in FEATURES.values() for c in cols]


class FeatureState:
    """지금까지 반영한 경기로 다음 경기의 특징을 계산한다.

    - add_result: 끝난 경기의 결과를 반영한다(끝난 날짜 순서로).
    - add_schedule: 시작한 경기의 일정을 반영한다(시작 날짜 순서로).
    - features: 아직 반영하지 않은 경기의 특징을 계산한다. 상태를 바꾸지 않는다.
    """

    def __init__(self, elo_params: EloParams = ELO_PARAMS):
        self.elo = EloState(elo_params)
        self.recent = {}        # 팀 -> 최근 30경기 (승, 득실차)
        self.team_season = {}   # (시즌, 팀) -> [득실차 합, 경기 수]
        self.h2h = {}           # (시즌, 홈, 원정) -> 홈팀 기준 [승, 경기 수]
        self.sp_hist = {}       # 투수 -> [(시즌, 내준 점수)]
        self.league = {}        # 시즌 -> [팀이 내준 점수 합, 팀 경기 수]
        self.last_game = {}     # 팀 -> 마지막 경기 시작일
        self.streak = {}        # 팀 -> (홈 여부, 연속 경기 수)
        self.sp_last = {}       # 투수 -> 마지막 선발 시작일
        self.park = {}          # (시즌, 구장) -> [홈 승, 승패 난 경기 수, 총득점, 경기 수]
        self.league_home = {}   # 시즌 -> [홈 승, 승패 난 경기 수]

    # ---------- 상태 갱신 ----------
    def add_result(self, season, home, away, home_starter, away_starter, home_score, away_score, stadium):
        s, d = season, home_score - away_score
        self.elo.update(home, away, s, home_score, away_score)
        lg = self.league.setdefault(s, [0, 0])
        lg[0] += home_score + away_score
        lg[1] += 2
        self.sp_hist.setdefault(home_starter, []).append((s, away_score))
        self.sp_hist.setdefault(away_starter, []).append((s, home_score))
        for team, diff in ((home, d), (away, -d)):
            ts = self.team_season.setdefault((s, team), [0, 0])
            ts[0] += diff
            ts[1] += 1
            if d != 0:
                self.recent.setdefault(team, deque(maxlen=30)).append((diff > 0, diff))
        pk = self.park.setdefault((s, stadium), [0, 0, 0, 0])
        pk[2] += home_score + away_score
        pk[3] += 1
        if d != 0:
            pk[0] += d > 0
            pk[1] += 1
            lh = self.league_home.setdefault(s, [0, 0])
            lh[0] += d > 0
            lh[1] += 1
            for key, won in (((s, home, away), d > 0), ((s, away, home), d < 0)):
                hh = self.h2h.setdefault(key, [0, 0])
                hh[0] += won
                hh[1] += 1

    def add_schedule(self, date, home, away, home_starter, away_starter):
        for team, is_home in ((home, True), (away, False)):
            self.last_game[team] = date
            was_home, cnt = self.streak.get(team, (is_home, 0))
            self.streak[team] = (is_home, cnt + 1 if was_home == is_home else 1)
        self.sp_last[home_starter] = self.sp_last[away_starter] = date

    # ---------- 특징 계산 ----------
    def _league_ra(self, s):
        tot, cnt = (sum(x) for x in zip(self.league.get(s, [0, 0]), self.league.get(s - 1, [0, 0])))
        return tot / cnt if cnt else 4.5

    def starter_record(self, pitcher, s):
        """(리그 평균 쪽으로 당긴 선발 경기 평균 실점, 이번·지난 시즌 선발 수)"""
        hist = [ra for ss, ra in self.sp_hist.get(pitcher, []) if ss in (s, s - 1)]
        return (sum(hist) + SP_PRIOR * self._league_ra(s)) / (len(hist) + SP_PRIOR), len(hist)

    def _park(self, st, s):
        years = range(s - PARK_SEASONS + 1, s + 1)
        w, dec, runs, cnt = (sum(x) for x in zip(*[self.park.get((y, st), [0, 0, 0, 0]) for y in years]))
        lw, ld = (sum(x) for x in zip(*[self.league_home.get(y, [0, 0]) for y in years]))
        home_rate = lw / ld if ld else 0.535
        avg_runs = 2 * self._league_ra(s)
        edge = (w + PARK_PRIOR * home_rate) / (dec + PARK_PRIOR) - home_rate
        run_env = (runs + PARK_PRIOR * avg_runs) / (cnt + PARK_PRIOR) - avg_runs
        return edge, run_env

    def form(self, team, size):
        """(최근 size경기 승률, 경기당 득실차)"""
        r = list(self.recent.get(team, ()))[-size:]
        if not r:
            return 0.5, 0.0
        return np.mean([w for w, _ in r]), np.mean([d for _, d in r])

    def season_rd(self, team, s):
        tot, cnt = self.team_season.get((s, team), [0, 0])
        return tot / (cnt + TEAM_PRIOR)

    @staticmethod
    def _rest(last, d):
        if last is None:
            return REST_CAP
        return min((d - last) / np.timedelta64(1, "D"), REST_CAP)

    def features(self, date, season, home, away, home_starter, away_starter, stadium) -> dict:
        s = season
        out = {}
        p = self.elo.predict(home, away, s)
        out["elo_logit"] = np.log(p / (1 - p))
        h_ra, h_n = self.starter_record(home_starter, s)
        a_ra, a_n = self.starter_record(away_starter, s)
        out["sp_ra_diff"] = a_ra - h_ra
        out["home_sp_starts"], out["away_sp_starts"] = min(h_n, 40), min(a_n, 40)
        out["sp_rest_diff"] = self._rest(self.sp_last.get(home_starter), date) - self._rest(self.sp_last.get(away_starter), date)
        for size in (10, 30):
            (hw, hd), (aw, ad) = self.form(home, size), self.form(away, size)
            out[f"win{size}_diff"], out[f"rd{size}_diff"] = hw - aw, hd - ad
        out["season_rd_diff"] = self.season_rd(home, s) - self.season_rd(away, s)
        out["rest_diff"] = self._rest(self.last_game.get(home), date) - self._rest(self.last_game.get(away), date)
        h_st, a_st = self.streak.get(home, (True, 0)), self.streak.get(away, (False, 0))
        out["home_stand"] = h_st[1] if h_st[0] else 0
        out["away_trip"] = a_st[1] if not a_st[0] else 0
        w, c = self.h2h.get((s, home, away), [0, 0])
        out["h2h"] = (w + H2H_PRIOR * 0.5) / (c + H2H_PRIOR) - 0.5
        out["park_home_edge"], out["park_runs"] = self._park(stadium, s)
        return out


def _rows(games: pd.DataFrame):
    cols = ["date", "completed_date", "season", "home_franchise", "away_franchise",
            "home_starter", "away_starter", "home_score", "away_score", "stadium"]
    return list(zip(*[games[c].to_numpy() for c in cols]))


def _result_args(r):
    return r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]


def build_features(games: pd.DataFrame) -> pd.DataFrame:
    """games와 같은 순서·길이의 특징 표를 돌려준다."""
    rows = _rows(games)
    starts = np.argsort(games["date"].to_numpy(), kind="stable")
    ends = np.argsort(games["completed_date"].to_numpy(), kind="stable")
    state = FeatureState()
    out = [None] * len(rows)
    j, pending, current_day = 0, [], None
    for i in starts:
        r = rows[i]
        if r[0] != current_day:
            for k in pending:  # 같은 날 시작한 경기의 일정은 그날 예측이 끝난 뒤 반영
                state.add_schedule(rows[k][0], rows[k][3], rows[k][4], rows[k][5], rows[k][6])
            pending, current_day = [], r[0]
        while j < len(rows) and rows[ends[j]][1] < r[0]:
            state.add_result(*_result_args(rows[ends[j]]))
            j += 1
        out[i] = state.features(r[0], r[2], r[3], r[4], r[5], r[6], r[9])
        pending.append(i)
    return pd.DataFrame(out, index=games.index, columns=ALL_COLUMNS)


def state_after(games: pd.DataFrame) -> FeatureState:
    """games를 모두 반영한 상태. 서비스에서 다음 경기를 예측할 때 쓴다."""
    rows = _rows(games)
    state = FeatureState()
    for k in np.argsort(games["completed_date"].to_numpy(), kind="stable"):
        state.add_result(*_result_args(rows[k]))
    for k in np.argsort(games["date"].to_numpy(), kind="stable"):
        r = rows[k]
        state.add_schedule(r[0], r[3], r[4], r[5], r[6])
    return state
