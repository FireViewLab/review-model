"""평가 지표와 보정. numpy만 쓴다."""

import math

import numpy as np


def average_precision(y, p) -> float:
    """PR-AUC(평균 정밀도). 점수가 높을수록 양성(의심)으로 본다."""
    order = np.argsort(-np.asarray(p))
    y = np.asarray(y)[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / max(y.sum(), 1))


def pr_points(y, p):
    """점수 내림차순 각 지점의 (임계값, 정밀도, 재현율)."""
    order = np.argsort(-np.asarray(p))
    ys, ps = np.asarray(y)[order], np.asarray(p)[order]
    tp = np.cumsum(ys)
    return ps, tp / np.arange(1, len(ys) + 1), tp / max(ys.sum(), 1)


def recall_at_precision(y, p, target: float) -> float:
    _, precision, recall = pr_points(y, p)
    ok = precision >= target
    return float(recall[ok].max()) if ok.any() else 0.0


def choose_threshold(y, p, target_precision: float):
    """정밀도 목표 이상인 지점 중 재현율이 가장 큰 임계값. 없으면 F1 최대 지점."""
    th, precision, recall = pr_points(y, p)
    ok = precision >= target_precision
    if ok.any():
        return float(th[int(np.argmax(np.where(ok, recall, -1)))]), "precision_target"
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(th[int(np.argmax(f1))]), "max_f1"


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def fit_temperature(logit_diff, y) -> float:
    """로그 손실을 최소화하는 temperature(격자 탐색)."""
    logit_diff, y = np.asarray(logit_diff, dtype=float), np.asarray(y, dtype=float)
    best, best_t = math.inf, 1.0
    for t in np.exp(np.linspace(math.log(0.05), math.log(20), 400)):
        q = np.clip(sigmoid(logit_diff / t), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


WILSON_Z = 1.959963984540054  # 양측 95%


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    """이항 비율의 Wilson 신뢰구간. 표본이 없으면 None."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def reliability_table(y, p, bins: int = 10) -> list[dict]:
    """0~1을 같은 폭 구간으로 나눠 구간별 평균 확률과 실제 양성 비율을 낸다. 1.0은 마지막 구간에 넣는다."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    index = np.clip((p * bins).astype(int), 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = index == b
        n = int(mask.sum())
        rows.append(
            {
                "low": b / bins,
                "high": (b + 1) / bins,
                "n": n,
                "mean_probability": float(p[mask].mean()) if n else None,
                "positive_rate": float(y[mask].mean()) if n else None,
            }
        )
    return rows


def expected_calibration_error(y, p, bins: int = 10) -> float | None:
    """ECE: 구간별 |평균 확률 - 양성 비율|을 구간 표본 수로 가중 평균한다. 표본이 없으면 None."""
    total = len(np.asarray(y))
    if total == 0:
        return None
    return float(
        sum(
            r["n"] / total * abs(r["mean_probability"] - r["positive_rate"])
            for r in reliability_table(y, p, bins)
            if r["n"]
        )
    )
