"""특징 묶음의 효과를 학습 기간 안에서 시계열 교차검증으로 확인한다.

2011~(y-1)년으로 학습하고 y년을 예측한다(y = 2016~2023). 검증 기간 2024~2025년은 쓰지 않는다.
실행: python src/features/ablation.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate.metrics import compare, evaluate
from features.build import FEATURES, build_features
from models.run_baselines import load_games

CV_YEARS = range(2016, 2024)


def cv_predict(X: pd.DataFrame, y: pd.Series, season: pd.Series) -> np.ndarray:
    pred = np.full(len(X), np.nan)
    for year in CV_YEARS:
        fit = season.between(2011, year - 1)
        test = season == year
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        model.fit(X[fit], y[fit])
        pred[test.to_numpy()] = model.predict_proba(X[test])[:, 1]
    return pred


def main() -> None:
    games = load_games()
    feats = build_features(games)
    keep = (games["season"] <= 2023) & ~games["is_tie"]
    games, feats = games[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)
    y, season = games["home_win"], games["season"]
    in_cv = season.isin(CV_YEARS).to_numpy()
    yt = y[in_cv].to_numpy()

    raw_elo = 1 / (1 + np.exp(-feats["elo_logit"]))
    sets = {
        "Elo 원래 확률": None,
        "Elo": ["elo"],
        "Elo + 선발": ["elo", "starter"],
        "Elo + 폼": ["elo", "form"],
        "Elo + 선발 + 폼": ["elo", "starter", "form"],
        "전체": ["elo", "starter", "form", "schedule"],
        "선발만(Elo 없이)": ["starter"],
    }
    preds = {}
    for name, groups in sets.items():
        if groups is None:
            preds[name] = raw_elo.to_numpy()[in_cv]
            continue
        cols = [c for g in groups for c in FEATURES[g]]
        preds[name] = cv_predict(feats[cols], y, season)[in_cv]

    base = preds["Elo"]
    rows = []
    for name, p in preds.items():
        t = evaluate(yt, p, n_boot=200)
        c = compare(yt, p, base)
        rows.append({"특징": name, "정확도": t.loc["accuracy", "value"], "log_loss": t.loc["log_loss", "value"],
                     "Elo 대비": c["log_loss_diff"], "차이_하한": c["ci_low"], "차이_상한": c["ci_high"]})
    print(f"시계열 교차검증 {CV_YEARS.start}~{CV_YEARS.stop - 1}년, {in_cv.sum():,}경기")
    print(pd.DataFrame(rows).round(5).to_string(index=False))

    cols = [c for g in ["elo", "starter", "form", "schedule"] for c in FEATURES[g]]
    fit = season.between(2011, 2023)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(feats.loc[fit, cols], y[fit])
    coef = pd.Series(model[-1].coef_[0], index=cols).sort_values(key=abs, ascending=False)
    print("\n전체 모델 계수(표준화 후, 2011~2023 학습):")
    print(coef.round(4).to_string())


if __name__ == "__main__":
    main()
