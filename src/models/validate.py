"""교차검증으로 고른 후보를 검증 기간(2024~2025)에서 평가한다.

2011~2023년 전체로 학습하고 2024~2025년을 예측한다.
실행: python src/models/validate.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate.metrics import calibration_table, compare, evaluate
from features.build import FEATURES
from models.compare_models import FEATURE_SETS, MODELS, load_data

CANDIDATES = [  # (특징 묶음, 모델). 첫 번째가 교차검증으로 고른 모델이다.
    ("핵심", "로지스틱 C=0.01"),
    ("핵심+구장", "LightGBM 잎3·500회·0.03"),
]


def main() -> None:
    games, feats = load_data()
    y, season = games["home_win"], games["season"]
    fit, valid = season.between(2011, 2023), season.between(2024, 2025)
    yv = y[valid].to_numpy()
    elo_p = (1 / (1 + np.exp(-feats.loc[valid, "elo_logit"]))).to_numpy()

    print(f"검증 2024~2025년 {valid.sum():,}경기")
    t = evaluate(yv, elo_p)
    print(f"\n[Elo 기준모델]\n{t.round(4).to_string()}")
    for set_name, model_name in CANDIDATES:
        cols = [c for g in FEATURE_SETS[set_name] for c in FEATURES[g]]
        p = MODELS[model_name]().fit(feats.loc[fit, cols], y[fit]).predict_proba(feats.loc[valid, cols])[:, 1]
        c = compare(yv, p, elo_p)
        cal = calibration_table(yv, p)
        print(f"\n[{set_name} · {model_name}]")
        print(evaluate(yv, p).round(4).to_string())
        print("Elo 대비 Log Loss:", {k: round(float(v), 5) for k, v in c.items()})
        print("보정(10구간) 예측-실제 최대 차이:", round(float((cal["predicted"] - cal["actual"]).abs().max()), 3))
        for year in (2024, 2025):
            m = (season[valid] == year).to_numpy()
            cy = compare(yv[m], p[m], elo_p[m])
            print(f"  {year}년 Elo 대비 {cy['log_loss_diff']:+.5f} ({cy['ci_low']:+.5f}~{cy['ci_high']:+.5f})")


if __name__ == "__main__":
    main()
