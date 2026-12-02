import json
import random

import pandas as pd
import pytest

from review_model.dataset import leakage

BASE = "배송이 빠르고 포장이 꼼꼼해서 만족스러운 구매였습니다"


def _write(path, rows):
    pd.DataFrame(rows, columns=["platform", "product_id", "review_id", "content", "y"]).to_csv(path, index=False)


def _split_dir(tmp_path):
    _write(
        tmp_path / "train.csv",
        [
            ("kurly", "p1", "t1", BASE, 0),
            ("kurly", "p2", "t2", "향이 너무 강해서 두 번 쓰고 버렸어요 아쉽네요", 1),
            ("kurly", "p3", "t3", "좋아요", 0),
        ],
    )
    _write(
        tmp_path / "val.csv",
        [("musinsa", "p4", "v1", "사이즈가 정사이즈보다 조금 크게 나온 편입니다", 0)],
    )
    _write(
        tmp_path / "test.csv",
        [
            ("kurly", "p5", "s1", BASE + "!!", 0),  # 문장부호만 다름 → 정규화 후 같은 본문
            ("kurly", "p6", "s2", "배송이 빠르고 포장이 꼼꼼해서 만족스러운 구매였습니당", 0),  # 끝 한 글자만 다름
            ("kurly", "p7", "s3", "좋아요", 0),  # 짧은 본문은 뺀다
        ],
    )
    return tmp_path


def test_shingles_and_jaccard():
    assert leakage.shingles("abcd", 3) == {"abc", "bcd"}
    assert leakage.shingles("ab", 3) == {"ab"}
    assert leakage.jaccard(frozenset("ab"), frozenset("bc")) == pytest.approx(1 / 3)


def test_near_duplicates_matches_brute_force():
    rng = random.Random(0)
    alphabet = "가나다라마바사아자차"
    base = ["".join(rng.choice(alphabet) for _ in range(rng.randint(10, 30))) for _ in range(40)]

    def mutate(text):
        chars = list(text)
        for _ in range(rng.randint(0, 3)):
            chars[rng.randrange(len(chars))] = rng.choice(alphabet)
        return "".join(chars)

    left = [leakage.shingles(t, 3) for t in base]
    right = [leakage.shingles(mutate(rng.choice(base)), 3) for _ in range(60)]
    for threshold in (0.5, 0.7, 0.8, 1.0):
        expected = {
            (i, j) for i, a in enumerate(left) for j, b in enumerate(right) if leakage.jaccard(a, b) >= threshold
        }
        found = {(i, j) for i, j, _ in leakage.near_duplicates(left, right, threshold)}
        assert found == expected
        assert expected  # 시험이 빈 비교가 되지 않도록


def test_check_counts_pairs_and_skips_short_text(tmp_path):
    result = leakage.check(leakage.split_paths([str(_split_dir(tmp_path))]), threshold=0.8)
    assert list(result["splits"]) == ["train", "val", "test"]
    assert result["splits"]["train"] == {"rows": 3, "checked": 2}
    assert result["by_pair"]["train|test"]["pairs"] == 2
    assert result["by_pair"]["train|test"]["jaccard_1"] == 1
    assert result["by_pair"]["train|test"]["train_rows"] == 1
    assert result["by_pair"]["train|val"]["pairs"] == 0
    ids = {(p["id_a"], p["id_b"]) for p in result["pairs"]}
    assert ids == {("kurly:t1", "kurly:s1"), ("kurly:t1", "kurly:s2")}


def test_threshold_one_keeps_only_identical(tmp_path):
    result = leakage.check(leakage.split_paths([str(_split_dir(tmp_path))]), threshold=1.0)
    assert [(p["id_a"], p["id_b"]) for p in result["pairs"]] == [("kurly:t1", "kurly:s1")]


def test_cli_output_has_ids_but_no_text(tmp_path, capsys):
    split = tmp_path / "split"
    split.mkdir()
    _split_dir(split)
    out = tmp_path / "leakage.json"
    with pytest.raises(SystemExit) as exit_info:
        leakage.main([str(split), str(out), "--fail-on-match"])
    assert exit_info.value.code == 1
    printed = capsys.readouterr().out
    written = out.read_text()
    assert json.loads(written)["by_pair"]["train|test"]["pairs"] == 2
    assert "kurly:t1" in written and "kurly:t1" not in printed  # ID는 파일에만, 표준 출력은 개수만
    for text in ("배송", "포장", "향이", "사이즈"):
        assert text not in written
        assert text not in printed


def test_needs_two_splits(tmp_path):
    _write(tmp_path / "train.csv", [])
    with pytest.raises(ValueError):
        leakage.split_paths([str(tmp_path)])
