"""사람이 검수한 운영 표본으로 등급(SAFE/WARN/DANGER)의 실제 정밀도와 확률 보정을 잰다.

torch 없이 돈다. 입력 CSV 컬럼(본문은 필요 없다):
  review_id         리뷰 ID(중복 확인용, 결과에는 쓰지 않는다)
  label             사람 검수 라벨. NORMAL, SUSPICIOUS, DISCLOSED_PROMO, UNCERTAIN, INVALID 중 하나
  text_probability  운영 응답의 보정된 의심 확률(0~1)
  level             (선택) 운영 응답 등급. 있으면 경계값으로 다시 낸 등급과 어긋난 건수를 센다

- 등급은 policy.json의 warn_cut·danger_cut으로 text_probability에서 다시 계산한다.
- 혼동표는 사람 라벨 5종 × 등급 3종이다.
- 정밀도는 NORMAL·SUSPICIOUS 표본만 쓴다(학습 대상과 같다). WARN·DANGER는 SUSPICIOUS 비율,
  SAFE는 NORMAL 비율이다. "WARN_OR_ABOVE"는 WARN과 DANGER를 합친 값으로, warn_cut을 정할 때의
  정밀도 목표(warn_target_precision)와 같은 기준이다. 구간은 Wilson 95%다.
- 보정은 같은 표본에서 같은 폭 구간으로 ECE와 구간별 표를 낸다. 표본을 등급별로 나눠 뽑았다면
  전체 ECE는 뽑은 비율에 따라 달라지므로 구간별 표를 같이 본다.

    python -m review_model.training.grade_eval reviewed.csv models/ptext-koelectra-v4.0/policy.json \\
        grade_eval.json [--bins 10]
"""

import argparse
import json
from collections import Counter

import numpy as np

from review_model.constants import LABELS, TARGET
from review_model.io import read_rows
from review_model.policy.config import PolicyConfig
from review_model.policy.rules import grade
from review_model.training.metrics import expected_calibration_error, reliability_table, wilson_interval

GRADES = ("SAFE", "WARN", "DANGER")
REQUIRED_COLUMNS = ("review_id", "label", "text_probability")


def _precision(hits: int, n: int, target: float | None = None) -> dict:
    ci = wilson_interval(hits, n)
    out = {
        "n": n,
        "hits": hits,
        "precision": round(hits / n, 4) if n else None,
        "ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
    }
    if target is not None:
        out["target"] = target
    return out


def _round_table(rows: list[dict]) -> list[dict]:
    return [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]


def evaluate(rows: list[dict[str, str]], policy: PolicyConfig, bins: int = 10) -> dict:
    """rows: 입력 CSV 행. 라벨이나 확률이 잘못되면 ValueError."""
    if rows:
        missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
        if missing:
            raise ValueError(f"컬럼이 없습니다: {', '.join(missing)}")
    ids = [r["review_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"review_id 중복 {len(ids) - len(set(ids))}건")
    labels = [r["label"].strip() for r in rows]
    unknown = sorted(set(labels) - set(LABELS))
    if unknown:
        raise ValueError(f"알 수 없는 라벨: {', '.join(unknown)}")
    prob = np.array([float(r["text_probability"]) for r in rows], dtype=float)
    if ((prob < 0) | (prob > 1) | np.isnan(prob)).any():
        raise ValueError("text_probability는 0~1이어야 합니다")
    levels = grade(prob, policy.cuts).tolist() if rows else []

    confusion = {label: dict.fromkeys(GRADES, 0) for label in LABELS}
    for label, level in zip(labels, levels, strict=True):
        confusion[label][level] += 1

    def count(label: str, grades: tuple[str, ...]) -> int:
        return sum(confusion[label][g] for g in grades)

    precision = {
        "SAFE": _precision(count("NORMAL", ("SAFE",)), count("NORMAL", ("SAFE",)) + count("SUSPICIOUS", ("SAFE",))),
        "WARN": _precision(count("SUSPICIOUS", ("WARN",)), count("NORMAL", ("WARN",)) + count("SUSPICIOUS", ("WARN",))),
        "DANGER": _precision(
            count("SUSPICIOUS", ("DANGER",)),
            count("NORMAL", ("DANGER",)) + count("SUSPICIOUS", ("DANGER",)),
            policy.danger_target_precision,
        ),
        "WARN_OR_ABOVE": _precision(
            count("SUSPICIOUS", ("WARN", "DANGER")),
            count("NORMAL", ("WARN", "DANGER")) + count("SUSPICIOUS", ("WARN", "DANGER")),
            policy.warn_target_precision,
        ),
    }

    target = np.array([label in TARGET for label in labels], dtype=bool)
    y = np.array([TARGET.get(label, 0) for label in labels], dtype=float)[target]
    p = prob[target]
    ece = expected_calibration_error(y, p, bins)
    calibration = {
        "n": int(target.sum()),
        "bins": bins,
        "ece": round(ece, 4) if ece is not None else None,
        "brier": round(float(np.mean((p - y) ** 2)), 4) if len(y) else None,
        "reliability": _round_table(reliability_table(y, p, bins)),
    }

    result = {
        "n": len(rows),
        "policy": {"version": policy.version, "warn_cut": policy.warn_cut, "danger_cut": policy.danger_cut},
        "labels": dict(Counter(labels)),
        "grades": {g: levels.count(g) for g in GRADES},
        "confusion": confusion,
        "precision": precision,
        "calibration": calibration,
    }
    if rows and "level" in rows[0]:
        served = [r["level"].strip() for r in rows]
        result["served_level_mismatch"] = sum(s != g for s, g in zip(served, levels, strict=True))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reviewed", help="검수 표본 CSV (review_id, label, text_probability[, level])")
    ap.add_argument("policy", help="policy.json (warn_cut, danger_cut)")
    ap.add_argument("out", help="결과 JSON 경로")
    ap.add_argument("--bins", type=int, default=10, help="보정 구간 수(같은 폭, 기본 10)")
    a = ap.parse_args(argv)
    if a.bins < 1:
        ap.error("--bins는 1 이상이어야 합니다")
    result = evaluate(read_rows(a.reviewed), PolicyConfig.load(a.policy), a.bins)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    with open(a.out, "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
