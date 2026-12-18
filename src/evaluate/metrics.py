"""모든 모델이 같이 쓰는 평가 코드."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


def _scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, EPS, 1 - EPS)
    out = {
        "accuracy": np.mean((p >= 0.5) == y),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
    }
    # 확률이 모두 같으면(항상 홈팀) 순서를 매길 수 없어 AUC가 0.5가 된다.
    out["roc_auc"] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return out


def evaluate(y, p, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """지표와 경기 단위 부트스트랩 95% 신뢰구간."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    point = _scores(y, p)
    rng = np.random.default_rng(seed)
    boots = [_scores(y[i], p[i]) for i in rng.integers(0, len(y), (n_boot, len(y)))]
    boots = pd.DataFrame(boots)
    return pd.DataFrame({
        "value": point,
        "ci_low": boots.quantile(0.025),
        "ci_high": boots.quantile(0.975),
    })


def compare(y, p_new, p_base, n_boot: int = 2000, seed: int = 0) -> dict:
    """같은 경기에서 두 모델의 Log Loss 차이(new - base). 음수면 new가 낫다.

    같은 경기를 함께 다시 뽑는 짝지은 부트스트랩이라, 두 구간을 따로 비교하는 것보다 정확하다.
    """
    y = np.asarray(y, int)
    loss = lambda p: -(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))
    d = loss(np.asarray(p_new, float)) - loss(np.asarray(p_base, float))
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return {
        "log_loss_diff": d.mean(),
        "ci_low": np.quantile(means, 0.025),
        "ci_high": np.quantile(means, 0.975),
        "p_new_not_better": np.mean(means >= 0),
    }


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """예측 확률 구간별 실제 승률. 잘 보정된 모델은 두 값이 비슷하다."""
    df = pd.DataFrame({"y": np.asarray(y, int), "p": np.asarray(p, float)})
    df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
    t = df.groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    t["ci_half"] = 1.96 * np.sqrt(t["actual"] * (1 - t["actual"]) / t["n"])
    return t.reset_index(drop=True)
