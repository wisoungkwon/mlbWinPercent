"""기준모델을 학습 기간에서 고르고 검증 기간에서 평가한다.

실행: python src/models/run_baselines.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate.metrics import compare, evaluate
from models.baselines import EloParams, always_home, elo, win_pct

TRAIN = range(2011, 2024)
VALID = range(2024, 2026)
GRID = {"k": [2, 3, 4, 5, 6, 8], "home_adv": [10, 15, 20, 25, 30, 35], "carry": [0.4, 0.5, 0.6, 0.7, 0.8]}


def load_games() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data/processed/games.csv", dtype={"game_seq": str},
                    parse_dates=["date", "completed_date"])
    assert g["season"].max() <= 2025, "시험 데이터(2026)가 섞였다"
    return g


def tune_elo(games: pd.DataFrame) -> pd.DataFrame:
    mask = games["season"].isin(TRAIN) & ~games["is_tie"]
    y = games.loc[mask, "home_win"].to_numpy()
    rows = []
    for k, h, c in itertools.product(*GRID.values()):
        p = elo(games, EloParams(k, h, c))[mask]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        rows.append(dict(k=k, home_adv=h, carry=c, log_loss=-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))
    return pd.DataFrame(rows).sort_values("log_loss")


def main() -> None:
    games = load_games()
    grid = tune_elo(games)
    best = grid.iloc[0]
    params = EloParams(float(best["k"]), float(best["home_adv"]), float(best["carry"]))
    print("Elo 설정 상위 5개(학습 2011~2023, Log Loss):")
    print(grid.head().to_string(index=False))
    print("선택:", params)

    train = games["season"].isin(TRAIN) & ~games["is_tie"]
    valid = games["season"].isin(VALID) & ~games["is_tie"]
    home_rate = games.loc[train, "home_win"].mean()
    preds = {
        "항상 홈팀": always_home(games, home_rate),
        "그 시점 승률 비교": win_pct(games),
        "Elo": elo(games, params),
    }
    y = games.loc[valid, "home_win"].to_numpy()
    print(f"\n검증 2024~2025: {valid.sum():,}경기, 실제 홈 승률 {y.mean():.1%}, 학습 기간 홈 승률 {home_rate:.1%}")
    for name, p in preds.items():
        t = evaluate(y, p[valid])
        if name == "그 시점 승률 비교":
            t = t.loc[["accuracy"]]  # 0과 1만 내므로 확률 지표는 의미가 없다
        print(f"\n[{name}]")
        print(t.round(4).to_string())
    c = compare(y, preds["Elo"][valid], preds["항상 홈팀"][valid])
    print("\nElo - 항상 홈팀 Log Loss 차이:", {k: round(float(v), 5) for k, v in c.items()})


if __name__ == "__main__":
    main()
