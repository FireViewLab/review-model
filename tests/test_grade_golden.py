"""등급 규칙 정답표: 서빙(review-ai-db)도 같은 파일로 같은 등급·지수를 내는지 확인한다."""

import json
import pathlib

import numpy as np

from review_model.policy.rules import Cuts, grade, policy_index

GOLDEN = json.loads((pathlib.Path(__file__).parent / "fixtures" / "v4_grade_golden.json").read_text())


def test_rules_reproduce_golden_cases():
    policy = GOLDEN["policy"]
    cuts = Cuts(warn=policy["warn_cut"], danger=policy["danger_cut"])
    probs = np.array([c["probability"] for c in GOLDEN["cases"]])
    assert grade(probs, cuts).tolist() == [c["level"] for c in GOLDEN["cases"]]
    assert policy_index(probs, cuts).tolist() == [c["policy_index"] for c in GOLDEN["cases"]]


def test_golden_covers_both_cut_edges():
    probs = {c["probability"] for c in GOLDEN["cases"]}
    assert {GOLDEN["policy"]["warn_cut"], GOLDEN["policy"]["danger_cut"], 0.0, 1.0} <= probs
