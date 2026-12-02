import json

import numpy as np
import pytest

from review_model.policy.config import PolicyConfig
from review_model.training import grade_eval
from review_model.training.metrics import expected_calibration_error, reliability_table, wilson_interval

POLICY = PolicyConfig(version="test", warn_cut=0.3, danger_cut=0.8)


def _rows(spec):
    """spec: [(라벨, 확률, 건수), ...] → 합성 검수 행."""
    rows = []
    for label, prob, n in spec:
        for _ in range(n):
            rows.append({"review_id": f"r{len(rows)}", "label": label, "text_probability": str(prob)})
    return rows


def test_wilson_interval_known_values():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    assert wilson_interval(0, 0) is None


def test_ece_and_reliability_table():
    # 0.1 구간: 확률 0.15, 양성 0/2 → 차이 0.15. 0.9 구간: 확률 0.95, 양성 2/2 → 차이 0.05.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.15, 0.15, 0.95, 0.95])
    table = reliability_table(y, p, bins=10)
    assert [r["n"] for r in table] == [0, 2, 0, 0, 0, 0, 0, 0, 0, 2]
    assert table[0]["mean_probability"] is None
    assert table[9]["positive_rate"] == 1.0
    assert expected_calibration_error(y, p, bins=10) == pytest.approx(0.10)
    assert expected_calibration_error([], [], bins=10) is None


def test_probability_one_falls_in_last_bin():
    table = reliability_table([1], [1.0], bins=5)
    assert table[-1]["n"] == 1


def test_confusion_and_precision():
    rows = _rows(
        [
            ("NORMAL", 0.1, 18),
            ("SUSPICIOUS", 0.1, 2),
            ("NORMAL", 0.5, 6),
            ("SUSPICIOUS", 0.5, 4),
            ("SUSPICIOUS", 0.9, 8),
            ("NORMAL", 0.9, 2),
            ("UNCERTAIN", 0.9, 3),
            ("DISCLOSED_PROMO", 0.5, 1),
        ]
    )
    out = grade_eval.evaluate(rows, POLICY)
    assert out["n"] == 44
    assert out["grades"] == {"SAFE": 20, "WARN": 11, "DANGER": 13}
    assert out["confusion"]["SUSPICIOUS"] == {"SAFE": 2, "WARN": 4, "DANGER": 8}
    assert out["confusion"]["UNCERTAIN"] == {"SAFE": 0, "WARN": 0, "DANGER": 3}
    assert out["confusion"]["INVALID"] == {"SAFE": 0, "WARN": 0, "DANGER": 0}

    precision = out["precision"]
    # UNCERTAIN·DISCLOSED_PROMO는 정밀도 분모에서 뺀다.
    assert precision["DANGER"]["n"] == 10
    assert precision["DANGER"]["precision"] == 0.8
    assert precision["DANGER"]["ci95"] == [0.4902, 0.9433]
    assert precision["DANGER"]["target"] == 0.8
    assert precision["WARN"]["precision"] == 0.4
    assert precision["SAFE"]["precision"] == 0.9
    assert precision["WARN_OR_ABOVE"] == {
        "n": 20,
        "hits": 12,
        "precision": 0.6,
        "ci95": [round(v, 4) for v in wilson_interval(12, 20)],
        "target": 0.5,
    }
    assert out["calibration"]["n"] == 40


def test_empty_grade_has_no_precision():
    out = grade_eval.evaluate(_rows([("NORMAL", 0.05, 5), ("UNCERTAIN", 0.9, 2)]), POLICY)
    for name in ("WARN", "DANGER", "WARN_OR_ABOVE"):
        assert out["precision"][name]["n"] == 0
        assert out["precision"][name]["precision"] is None
        assert out["precision"][name]["ci95"] is None
    assert out["grades"]["DANGER"] == 2  # 등급은 있지만 정밀도 분모(NORMAL·SUSPICIOUS)는 0이다.
    json.dumps(out)  # NaN 없이 직렬화된다.


def test_empty_input():
    out = grade_eval.evaluate([], POLICY)
    assert out["n"] == 0
    assert out["calibration"]["ece"] is None
    assert out["calibration"]["brier"] is None


def test_grade_uses_cut_edges():
    out = grade_eval.evaluate(_rows([("NORMAL", 0.3, 1), ("SUSPICIOUS", 0.8, 1), ("NORMAL", 0.2999, 1)]), POLICY)
    assert out["grades"] == {"SAFE": 1, "WARN": 1, "DANGER": 1}


def test_served_level_mismatch_counted():
    rows = _rows([("NORMAL", 0.1, 2), ("SUSPICIOUS", 0.9, 1)])
    for r, level in zip(rows, ["SAFE", "WARN", "DANGER"], strict=True):
        r["level"] = level
    assert grade_eval.evaluate(rows, POLICY)["served_level_mismatch"] == 1


@pytest.mark.parametrize(
    "row",
    [
        {"review_id": "r0", "label": "SPAM", "text_probability": "0.5"},
        {"review_id": "r0", "label": "NORMAL", "text_probability": "1.5"},
        {"review_id": "r0", "label": "NORMAL"},
    ],
)
def test_invalid_rows_rejected(row):
    with pytest.raises((ValueError, KeyError)):
        grade_eval.evaluate([row], POLICY)


def test_duplicate_review_id_rejected():
    rows = _rows([("NORMAL", 0.1, 2)])
    rows[1]["review_id"] = rows[0]["review_id"]
    with pytest.raises(ValueError):
        grade_eval.evaluate(rows, POLICY)


def test_cli_writes_json(tmp_path):
    reviewed = tmp_path / "reviewed.csv"
    reviewed.write_text("review_id,label,text_probability,level\nr1,SUSPICIOUS,0.9,DANGER\nr2,NORMAL,0.1,SAFE\n")
    policy = tmp_path / "policy.json"
    POLICY.save(policy)
    out = tmp_path / "out.json"
    grade_eval.main([str(reviewed), str(policy), str(out), "--bins", "5"])
    result = json.loads(out.read_text())
    assert result["precision"]["DANGER"]["precision"] == 1.0
    assert result["served_level_mismatch"] == 0
    assert len(result["calibration"]["reliability"]) == 5
