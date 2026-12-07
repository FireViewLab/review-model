"""split CSV끼리 거의 같은 본문(근접 중복)이 걸쳐 있는지 찾는다.

split.py는 정규화 본문이 완전히 같은 경우만 한 묶음으로 잇는다. 여기서는 글자 몇 개만 다른 본문도 찾는다.

- 본문을 text.normalize로 정규화하고 글자 n-gram 집합(기본 3글자)을 만든다.
- 두 split의 리뷰 쌍마다 Jaccard 유사도가 기준(기본 0.8) 이상이면 근접 중복으로 센다.
  후보는 prefix filtering으로 좁히고 Jaccard는 정확히 계산한다(근사 없음).
- 정규화 본문이 --min-length(기본 10)자보다 짧으면 뺀다. split.py의 본문 묶음 기준과 같다.
- 결과에는 split 쌍별 개수와 리뷰 ID(platform:review_id)만 쓴다. 본문은 출력하지 않는다.

    python -m review_model.dataset.leakage split leakage.json [--threshold 0.8] [--ngram 3]
    python -m review_model.dataset.leakage split/train.csv split/test.csv leakage.json --fail-on-match
"""

import argparse
import itertools
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence

from review_model.io import read_rows
from review_model.text import normalize

SPLIT_ORDER = ("train", "val", "test")


def shingles(text: str, n: int) -> frozenset[str]:
    """정규화된 본문의 글자 n-gram 집합. n보다 짧으면 본문 하나를 원소로 쓴다."""
    if len(text) <= n:
        return frozenset({text})
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def near_duplicates(
    left: Sequence[frozenset], right: Sequence[frozenset], threshold: float
) -> list[tuple[int, int, float]]:
    """Jaccard >= threshold인 (left 위치, right 위치, 유사도) 목록.

    드문 n-gram부터 정렬해 앞쪽 |x| - ceil(t|x|) + 1개(prefix)만 색인한다. Jaccard가 t 이상인 두 집합은
    prefix에서 적어도 하나를 공유하므로 빠뜨리는 쌍이 없다.
    """
    freq = Counter(token for s in itertools.chain(left, right) for token in s)

    def prefix(s: frozenset) -> list[str]:
        tokens = sorted(s, key=lambda t: (freq[t], t))
        keep = len(tokens) - math.ceil(threshold * len(tokens) - 1e-9) + 1
        return tokens[:keep]

    index: dict[str, list[int]] = defaultdict(list)
    for j, s in enumerate(right):
        for token in prefix(s):
            index[token].append(j)
    found = []
    for i, s in enumerate(left):
        candidates = {j for token in prefix(s) for j in index.get(token, ())}
        for j in sorted(candidates):
            other = right[j]
            if min(len(s), len(other)) < threshold * max(len(s), len(other)):
                continue
            sim = jaccard(s, other)
            if sim >= threshold:
                found.append((i, j, sim))
    return found


def load(path: pathlib.Path, ngram: int, min_length: int) -> tuple[list[str], list[frozenset], int]:
    """split CSV → (리뷰 ID, n-gram 집합, 전체 행 수). 짧은 본문은 뺀다."""
    rows = read_rows(path)
    ids, sets = [], []
    for r in rows:
        text = normalize(r.get("content") or "")
        if len(text) < min_length:
            continue
        ids.append(f"{r['platform']}:{r['review_id']}" if "platform" in r else r["review_id"])
        sets.append(shingles(text, ngram))
    return ids, sets, len(rows)


def split_paths(inputs: Sequence[str]) -> dict[str, pathlib.Path]:
    """디렉터리 하나면 그 안의 *.csv, 아니면 주어진 파일들. 이름은 파일 이름(확장자 제외)이다."""
    if len(inputs) == 1 and pathlib.Path(inputs[0]).is_dir():
        paths = sorted(pathlib.Path(inputs[0]).glob("*.csv"))
    else:
        paths = [pathlib.Path(p) for p in inputs]
    named = {p.stem: p for p in paths}
    if len(named) < 2:
        raise ValueError("split CSV가 두 개 이상 필요합니다")
    if len(named) != len(paths):
        raise ValueError("split 이름(파일 이름)이 겹칩니다")
    rank = {name: i for i, name in enumerate(SPLIT_ORDER)}
    return dict(sorted(named.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0])))


def check(paths: dict[str, pathlib.Path], threshold: float = 0.8, ngram: int = 3, min_length: int = 10) -> dict:
    data = {name: load(path, ngram, min_length) for name, path in paths.items()}
    by_pair, pairs = {}, []
    for a, b in itertools.combinations(data, 2):
        (ids_a, sets_a, _), (ids_b, sets_b, _) = data[a], data[b]
        found = near_duplicates(sets_a, sets_b, threshold)
        by_pair[f"{a}|{b}"] = {
            "pairs": len(found),
            "jaccard_1": sum(sim == 1.0 for _, _, sim in found),
            f"{a}_rows": len({i for i, _, _ in found}),
            f"{b}_rows": len({j for _, j, _ in found}),
        }
        pairs += [
            {"split_a": a, "id_a": ids_a[i], "split_b": b, "id_b": ids_b[j], "jaccard": round(sim, 4)}
            for i, j, sim in found
        ]
    return {
        "threshold": threshold,
        "ngram": ngram,
        "min_length": min_length,
        "splits": {name: {"rows": total, "checked": len(ids)} for name, (ids, _, total) in data.items()},
        "by_pair": by_pair,
        "pairs": pairs,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "inputs", nargs="+", help="split 디렉터리 하나 또는 split CSV 여러 개 (platform, review_id, content)"
    )
    ap.add_argument("out", help="결과 JSON 경로 (쌍별 리뷰 ID 포함, 본문 없음)")
    ap.add_argument("--threshold", type=float, default=0.8, help="Jaccard 기준(0~1], 기본 0.8")
    ap.add_argument("--ngram", type=int, default=3, help="글자 n-gram 길이, 기본 3")
    ap.add_argument("--min-length", type=int, default=10, help="이보다 짧은 정규화 본문은 뺀다, 기본 10")
    ap.add_argument("--fail-on-match", action="store_true", help="근접 중복이 하나라도 있으면 종료 코드 1")
    a = ap.parse_args(argv)
    if not 0 < a.threshold <= 1:
        ap.error("--threshold는 0 초과 1 이하여야 합니다")
    if a.ngram < 1:
        ap.error("--ngram은 1 이상이어야 합니다")
    try:
        paths = split_paths(a.inputs)
    except ValueError as e:
        ap.error(str(e))

    result = check(paths, a.threshold, a.ngram, a.min_length)
    pathlib.Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    summary = {k: v for k, v in result.items() if k != "pairs"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if a.fail_on_match and result["pairs"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
