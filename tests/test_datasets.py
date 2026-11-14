import pandas as pd
import pytest
from media_sentiment import datasets as D


def test_read_table_encodings_and_limits(monkeypatch):
    raw = "review,sentiment\nЧудова гра,Positive\n".encode("cp1251")
    df = D.read_table(raw, "x.csv")
    assert len(df) == 1
    with pytest.raises(D.DatasetError):
        D.read_table(b"x", "x.exe")
    with pytest.raises(D.DatasetError):
        D.read_table(b"review\n", "x.csv")           # empty
    monkeypatch.setenv("MSA_MAX_ROWS", "2")
    with pytest.raises(D.DatasetError):
        D.read_table(b"review\na\nb\nc\n", "x.csv")
    monkeypatch.setenv("MSA_MAX_UPLOAD_MB", "0")
    with pytest.raises(D.DatasetError):
        D.read_table(b"review\na\n", "x.csv")


def test_jsonl_and_json():
    assert len(D.read_table(b'{"review":"a b"}\n{"review":"c d"}\n', "x.jsonl")) == 2
    assert len(D.read_table(b'{"reviews":[{"review":"a b"}]}', "x.json")) == 1


def test_label_normalisation():
    f = D.normalise_label
    assert [f(v) for v in ["Positive", "1", True, "Recommended", "not recommended", 0, "neutral", "banana", None]] == \
        ["Positive", "Positive", "Positive", "Positive", "Negative", "Negative", "Neutral", None, None]


def test_prepare_counts_missing_duplicates_invalid():
    raw = pd.DataFrame({"review": ["Great game", "great game!", None, "", "Awful, crashes", "???", "ok fine"],
                        "sentiment": ["Positive", "Positive", "Positive", "Negative", "Negative", "Positive", "weird"]})
    p = D.prepare_dataset(raw, D.suggest_mapping(raw))
    s = p.summary
    assert s["missing_reviews"] == 2 and s["duplicate_reviews"] == 1 and s["invalid_labels"] == 1
    assert s["rows_kept"] == 4 and s["unprocessable_rows"] == 1          # '???'
    assert any("unrecognised" in w for w in p.warnings)


def test_prepare_requires_text_column():
    with pytest.raises(D.DatasetError):
        D.prepare_dataset(pd.DataFrame({"a": [1]}), {"text": None})


def test_all_empty_dataset_rejected():
    with pytest.raises(D.DatasetError):
        D.prepare_dataset(pd.DataFrame({"review": [None, " "]}), {"text": "review"})


def test_timestamps_seconds_and_playtime_minutes():
    raw = pd.DataFrame({"review": ["good game", "bad game"], "timestamp_created": [1700000000, 1700086400],
                        "author_playtime_forever": [120, 60]})
    p = D.prepare_dataset(raw, D.suggest_mapping(raw))
    assert p.summary["has_timestamps"] and p.df["playtime_hours"].tolist() == [2.0, 1.0]


def test_no_timestamps_flag():
    p = D.prepare_dataset(pd.DataFrame({"review": ["good game"]}), {"text": "review"})
    assert p.summary["has_timestamps"] is False


def test_fingerprint_order_independent(fixture_df):
    assert D.fingerprint(fixture_df) == D.fingerprint(fixture_df.sample(frac=1, random_state=1))


def test_splits_stratified_disjoint_and_reproducible(fixture_df):
    a = D.make_splits(fixture_df, seed=1)
    b = D.make_splits(fixture_df, seed=1)
    tr, va, te, rep = a
    assert set(tr["text"]).isdisjoint(te["text"]) and set(tr["text"]).isdisjoint(va["text"])
    assert tr["text"].tolist() == b[0]["text"].tolist()
    assert abs((tr["label"] == "Positive").mean() - (te["label"] == "Positive").mean()) < 0.1
    assert "near_duplicates_test_vs_train" in rep


def test_near_duplicate_leak_detected():
    train = ["the graphics are amazing and the story is good"] * 1 + ["boring and terrible game"]
    assert D.near_duplicate_pairs(train, ["The graphics are amazing and the story is good!"], 0.9) == 1
    assert D.near_duplicate_pairs(train, ["completely different words here"], 0.9) == 0


def test_split_needs_two_classes():
    df = pd.DataFrame({"text": ["good game"] * 30, "label": ["Positive"] * 30, "status": "ok"})
    with pytest.raises(D.DatasetError):
        D.make_splits(df)
