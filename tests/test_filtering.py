import pandas as pd
import pytest
from media_sentiment.filtering import FilterError, filter_run_frame, paginate, search_text

DF = pd.DataFrame({"text": ["Great game (10/10)", "price is $$ high", "a+b=c", "plain"]})


@pytest.mark.parametrize("q,n", [("(10/10)", 1), ("$$", 1), ("a+b", 1), ("GREAT", 1), ("[", 0), ("*", 0), ("", 4)])
def test_literal_search_never_breaks(q, n):
    assert len(search_text(DF, q)) == n


def test_regex_mode_validated():
    assert len(search_text(DF, r"^pl", regex=True)) == 1
    with pytest.raises(FilterError):
        search_text(DF, "(", regex=True)
    with pytest.raises(FilterError):
        search_text(DF, "a" * 300, regex=True)


def test_paginate_bounds():
    d = pd.DataFrame({"x": range(25)})
    p, pages = paginate(d, 3, 10)
    assert pages == 3 and len(p) == 5
    assert len(paginate(d, 99, 10)[0]) == 5 and len(paginate(d, 0, 10)[0]) == 10


def test_filter_run_frame():
    f = pd.DataFrame({"review_id": list("abcd"), "predicted": ["Positive", "Negative", "Uncertain", "Positive"],
                      "confidence": [.9, .8, .5, .7],
                      "published_at": pd.to_datetime(["2024-01-01", "2024-01-05", None, "2024-02-01"], utc=True)})
    assert len(filter_run_frame(f, sentiments=["Positive"])) == 2
    assert filter_run_frame(f, date_range=(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-31")))["review_id"].tolist() == ["b"]
    assert len(filter_run_frame(f, min_conf=0.75)) == 2
    assert len(filter_run_frame(f, review_ids={"a", "d"})) == 2
