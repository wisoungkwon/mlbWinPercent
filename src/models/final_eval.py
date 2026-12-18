"""5단계 최종 평가: 2026년 시험 데이터로 단 한 번 평가한다.

    python src/models/final_eval.py --dry-run   # 연습: 2011~2024년 학습, 2025년 평가(이미 본 데이터)
    python src/models/final_eval.py             # 실제: 2011~2025년 학습, 2026년 평가(한 번만)

실제 평가는 다음 경우 실행되지 않는다.
- 커밋하지 않은 변경이 있을 때: 평가한 코드가 무엇인지 커밋으로 남기기 위해서
- 결과 파일(docs/final-test-2026.md)이 이미 있을 때: 결과를 보고 고쳐서 다시 재는 것을 막기 위해서
"""
import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate.metrics import calibration_table, compare, evaluate
from features.build import build_features
from ingest.retrosheet import load_raw, to_common
from models.baselines import always_home
from models.final_model import C, FEATURE_COLUMNS, FIRST_TRAIN_SEASON, train

TEST_SEASON = 2026
RESULT_PATH = ROOT / "docs" / "final-test-2026.md"
PRED_PATH = ROOT / "data" / "processed" / "test_predictions_2026.csv"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run(test_season: int) -> tuple[str, pd.DataFrame]:
    last_train = test_season - 1
    games = to_common(load_raw(last_season=test_season))
    if games["season"].max() != test_season:
        raise SystemExit(f"{test_season}년 경기가 없습니다. gl{test_season}.zip을 data/raw/retrosheet/에 넣으세요.")
    feats = build_features(games)
    model = train(games, feats, last_train)

    test = (games["season"] == test_season) & ~games["is_tie"]
    fit = games["season"].between(FIRST_TRAIN_SEASON, last_train) & ~games["is_tie"]
    y = games.loc[test, "home_win"].to_numpy()
    p_model = model.predict_proba(feats.loc[test, FEATURE_COLUMNS])[:, 1]
    p_elo = (1 / (1 + np.exp(-feats.loc[test, "elo_logit"]))).to_numpy()
    p_home = always_home(games, games.loc[fit, "home_win"].mean())[test.to_numpy()]

    rows = []
    for name, p in [("항상 홈팀", p_home), ("Elo", p_elo), ("최종 모델", p_model)]:
        t = evaluate(y, p)
        f = lambda m, pct=False: (f"{t.loc[m, 'value']:.1%} ({t.loc[m, 'ci_low']:.1%}~{t.loc[m, 'ci_high']:.1%})" if pct
                                  else f"{t.loc[m, 'value']:.4f} ({t.loc[m, 'ci_low']:.4f}~{t.loc[m, 'ci_high']:.4f})")
        rows.append(f"| {name} | {f('accuracy', True)} | {f('log_loss')} | {f('brier')} | {t.loc['roc_auc', 'value']:.3f} |")
    c = compare(y, p_model, p_elo)
    cal = calibration_table(y, p_model)
    verdict = ("**Elo보다 낫다**(차이의 95% 구간이 모두 0 미만)" if c["ci_high"] < 0 else
               "**Elo보다 나쁘다**(차이의 95% 구간이 모두 0 초과)" if c["ci_low"] > 0 else
               "**Elo와 차이를 확인할 수 없다**(차이의 95% 구간이 0을 포함)")

    report = f"""# 최종 평가: {test_season}년

- 평가일: {date.today()}
- 평가한 코드: 커밋 `{git('rev-parse', '--short', 'HEAD')}`
- 모델: 표준화 + 로지스틱 회귀(C={C}), 특징 {len(FEATURE_COLUMNS)}개
- 학습: {FIRST_TRAIN_SEASON}~{last_train}년 {fit.sum():,}경기 / 시험: {test_season}년 {test.sum():,}경기(무승부 제외)
- 실제 홈 승률 {y.mean():.1%}

| 모델 | 정확도 | Log Loss | Brier | ROC-AUC |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

괄호는 경기 단위 부트스트랩 95% 신뢰구간이다.

## 판정

최종 모델 − Elo Log Loss 차이: {c['log_loss_diff']:+.5f} (95% 구간 {c['ci_low']:+.5f}~{c['ci_high']:+.5f})

{verdict}

## 확률 보정 (10구간)

| 예측 평균 | 실제 승률 | 경기 수 |
|---:|---:|---:|
""" + "\n".join(f"| {r.predicted:.1%} | {r.actual:.1%} | {r.n} |" for r in cal.itertuples()) + "\n"

    preds = games.loc[test, ["game_id", "date", "home_team", "away_team", "home_score", "away_score",
                             "home_starter_name", "away_starter_name", "home_win"]].copy()
    preds["p_model"], preds["p_elo"] = p_model, p_elo
    preds = pd.concat([preds, feats.loc[test, FEATURE_COLUMNS]], axis=1)
    return report, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="2025년으로 연습 실행. 아무 파일도 쓰지 않는다.")
    args = parser.parse_args()

    if args.dry_run:
        report, _ = run(2025)
        print(report.replace("# 최종 평가: 2025년", "# [연습] 2025년(이미 본 검증 데이터)"))
        return

    if RESULT_PATH.exists():
        raise SystemExit(f"이미 평가했습니다: {RESULT_PATH}. 시험 데이터는 한 번만 평가합니다.")
    if git("status", "--porcelain"):
        raise SystemExit("커밋하지 않은 변경이 있습니다. 먼저 커밋한 뒤 평가하세요.")
    report, preds = run(TEST_SEASON)
    RESULT_PATH.write_text(report, encoding="utf-8")
    PRED_PATH.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PRED_PATH, index=False, encoding="utf-8")
    print(report)
    print(f"저장: {RESULT_PATH}, {PRED_PATH}")


if __name__ == "__main__":
    main()
