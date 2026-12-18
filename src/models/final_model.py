"""최종 모델 정의(2026-12-17 확정). 최종 평가와 서비스가 이 파일을 같이 쓴다.

근거: docs/experiments.md "모델 비교와 검증"
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from features.build import FEATURES

FEATURE_GROUPS = ["elo", "starter", "form"]
FEATURE_COLUMNS = [c for g in FEATURE_GROUPS for c in FEATURES[g]]
C = 0.01
# 2026-12-18 확정: 2026년 예측에는 설정은 그대로 두고 2011~2025년으로 다시 학습한다.
FIRST_TRAIN_SEASON = 2011


def make_model() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def train(games: pd.DataFrame, feats: pd.DataFrame, last_train_season: int) -> Pipeline:
    """FIRST_TRAIN_SEASON~last_train_season년의 무승부가 아닌 경기로 학습한다."""
    mask = games["season"].between(FIRST_TRAIN_SEASON, last_train_season) & ~games["is_tie"]
    return make_model().fit(feats.loc[mask, FEATURE_COLUMNS], games.loc[mask, "home_win"])
