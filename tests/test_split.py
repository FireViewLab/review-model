import pandas as pd
import pytest

from review_model.dataset.split import parse_ratio, split_labels


def _labels(n=300):
    rows = []
    for i in range(n):
        rows.append(
            {
                "platform": ["kurly", "musinsa", "elevenst"][i % 3],
                "product_id": f"p{i // 4}",  # 상품당 4건
                "review_id": f"r{i}",
                "author_hash": "masked-abc" if i % 5 == 0 else f"a{i % 40}",
                "content": f"리뷰 본문 {i} 입니다 충분히 긴 문장" if i % 7 else "같은 문장이 반복되는 리뷰 본문입니다",
                "label": ["NORMAL", "NORMAL", "SUSPICIOUS", "UNCERTAIN"][i % 4],
            }
        )
    return pd.DataFrame(rows)


def test_split_has_no_product_or_text_leakage():
    df, excluded = split_labels(_labels())
    assert excluded == {"UNCERTAIN": 75}
    assert set(df.split) <= {"train", "val", "test"}
    assert (df.groupby(df.platform + "|" + df.product_id).split.nunique() == 1).all()
    assert df[df.content.str.startswith("같은 문장")].split.nunique() == 1


def test_masked_authors_do_not_link_groups():
    df = _labels(40)
    df["author_hash"] = "masked-same"
    df["content"] = [f"서로 다른 본문 번호 {i} 입니다" for i in range(len(df))]
    out, _ = split_labels(df)
    # 마스킹 닉네임이 같아도 상품이 다르면 같은 묶음이 아니다.
    assert out.group.nunique() == (out.platform + "|" + out.product_id).nunique()


def test_duplicate_review_ids_counted_once():
    df = pd.concat([_labels(20), _labels(20)])
    out, _ = split_labels(df)
    assert out.review_id.is_unique


def _dated(n=200):
    """상품·본문·작성자가 모두 다른 리뷰. i가 클수록 최근에 쓴 리뷰다."""
    start = pd.Timestamp("2026-01-01")
    return pd.DataFrame(
        {
            "platform": "kurly",
            "product_id": [f"p{i}" for i in range(n)],
            "review_id": [f"r{i}" for i in range(n)],
            "author_hash": [f"a{i}" for i in range(n)],
            "content": [f"서로 다른 리뷰 본문 번호 {i} 입니다" for i in range(n)],
            "label": ["NORMAL", "SUSPICIOUS"] * (n // 2),
            "written_date": [str((start + pd.Timedelta(days=i)).date()) for i in range(n)],
        }
    )


def test_default_split_unchanged_by_ratio_argument():
    a, _ = split_labels(_labels())
    b, _ = split_labels(_labels(), by="group", ratio={"train": 0.7, "val": 0.15, "test": 0.15})
    assert a.split.tolist() == b.split.tolist()


def test_time_split_orders_oldest_to_newest():
    df, _ = split_labels(_dated(), by="time", ratio={"train": 0.6, "val": 0.2, "test": 0.2})
    df["day"] = pd.to_datetime(df.written_date)
    assert df.split.value_counts().to_dict() == {"train": 120, "val": 40, "test": 40}
    assert df[df.split == "train"].day.max() < df[df.split == "val"].day.min()
    assert df[df.split == "val"].day.max() < df[df.split == "test"].day.min()


def test_time_split_keeps_groups_whole():
    df = _dated(100)
    # 가장 오래된 리뷰와 가장 최근 리뷰가 같은 상품이면 한 묶음으로 최근 쪽(test)에 간다.
    df.loc[0, "product_id"] = df.loc[99, "product_id"]
    out, _ = split_labels(df, by="time")
    assert out[out.review_id.isin(["r0", "r99"])].split.tolist() == ["test", "test"]


def test_time_split_requires_dates():
    df = _dated(10)
    df.loc[3, "written_date"] = "날짜 아님"
    with pytest.raises(ValueError):
        split_labels(df, by="time")
    with pytest.raises(ValueError):
        split_labels(_labels(), by="time")


def test_parse_ratio():
    assert parse_ratio("0.8,0.1,0.1") == {"train": 0.8, "val": 0.1, "test": 0.1}
    for bad in ("0.5,0.5", "0.7,0.2,0.2", "1.2,-0.1,-0.1"):
        with pytest.raises(ValueError):
            parse_ratio(bad)
