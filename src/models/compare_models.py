"""모델 비교: 같은 시계열 교차검증(2016~2023)으로 로지스틱 회귀, 랜덤 포레스트, LightGBM을 비교한다.

실행: python src/models/compare_models.py
검증 기간 2024~2025년은 여기서 쓰지 않는다. 후보를 고른 뒤 validate.py에서 한 번 평가한다.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate.metrics import calibration_table, compare, evaluate
from features.build import FEATURES, build_features
from models.run_baselines import load_games

warnings.filterwarnings("ignore", message="X does not have valid feature names")
CV_YEARS = range(2016, 2024)
FEATURE_SETS = {
    "핵심": ["elo", "starter", "form"],
    "핵심+구장": ["elo", "starter", "form", "park"],
    "전체": ["elo", "starter", "form", "schedule", "park"],
}


def logreg(c):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def forest(depth, leaf):
    return lambda: RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                                          max_features=0.5, n_jobs=-1, random_state=0)


def lgbm(leaves, n, lr):
    return lambda: LGBMClassifier(num_leaves=leaves, n_estimators=n, learning_rate=lr, min_child_samples=200,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                  random_state=0, verbose=-1)


MODELS = {
    "로지스틱 C=0.01": logreg(0.01),
    "로지스틱 C=1": logreg(1.0),
    "랜덤포레스트 깊이6": forest(6, 200),
    "랜덤포레스트 깊이10": forest(10, 200),
    "LightGBM 잎7·300회·0.02": lgbm(7, 300, 0.02),
    "LightGBM 잎7·600회·0.02": lgbm(7, 600, 0.02),
    "LightGBM 잎15·300회·0.02": lgbm(15, 300, 0.02),
    "LightGBM 잎3·500회·0.03": lgbm(3, 500, 0.03),
}


def load_data():
    games = load_games()
    feats = build_features(games)
    keep = ~games["is_tie"]
    return games[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)


def cv_predict(make, X, y, season) -> np.ndarray:
    pred = np.full(len(X), np.nan)
    for year in CV_YEARS:
        fit, test = season.between(2011, year - 1), season == year
        pred[test.to_numpy()] = make().fit(X[fit], y[fit]).predict_proba(X[test])[:, 1]
    return pred


def main() -> None:
    games, feats = load_data()
    y, season = games["home_win"], games["season"]
    in_cv = season.isin(CV_YEARS).to_numpy()
    yt = y[in_cv].to_numpy()
    elo_p = (1 / (1 + np.exp(-feats["elo_logit"]))).to_numpy()[in_cv]

    rows, preds = [], {}
    for set_name, groups in FEATURE_SETS.items():
        cols = [c for g in groups for c in FEATURES[g]]
        for model_name, make in MODELS.items():
            p = cv_predict(make, feats[cols], y, season)[in_cv]
            preds[(set_name, model_name)] = p
            t = evaluate(yt, p, n_boot=200)
            c = compare(yt, p, elo_p)
            cal = calibration_table(yt, p)
            rows.append({"특징": set_name, "모델": model_name,
                         "정확도": t.loc["accuracy", "value"], "log_loss": t.loc["log_loss", "value"],
                         "Elo대비": c["log_loss_diff"], "하한": c["ci_low"], "상한": c["ci_high"],
                         "보정오차": np.average((cal["predicted"] - cal["actual"]).abs(), weights=cal["n"])})
            print(f"{set_name:6s} {model_name:24s} log_loss {t.loc['log_loss', 'value']:.5f}", flush=True)
    res = pd.DataFrame(rows).sort_values("log_loss")
    print(f"\n시계열 교차검증 {CV_YEARS.start}~{CV_YEARS.stop - 1}년, {in_cv.sum():,}경기. Elo 원래 확률 log_loss "
          f"{evaluate(yt, elo_p, n_boot=10).loc['log_loss', 'value']:.5f}")
    print(res.round(5).to_string(index=False))
    res.to_csv(ROOT / "data/processed/model_cv_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
