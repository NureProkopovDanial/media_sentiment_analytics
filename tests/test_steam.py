import pytest
import requests
from media_sentiment import steam as S


def review(i, up=True, ts=1_700_000_000):
    return {"recommendationid": str(i), "review": f"review {i} text", "voted_up": up, "timestamp_created": ts + i,
            "votes_up": i, "language": "english", "author": {"playtime_forever": 600, "playtime_at_review": 120}}


class Resp:
    def __init__(self, status=200, body=None, headers=None, bad_json=False):
        self.status_code, self._b, self.headers, self._bad = status, body, headers or {}, bad_json

    def json(self):
        if self._bad:
            raise ValueError("bad")
        return self._b


class Sess:
    def __init__(self, resps):
        self.resps, self.calls = list(resps), []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        r = self.resps.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


nosleep = lambda s: None  # noqa: E731


def page(ids, cursor):
    return Resp(200, {"response": {"query_summary": {"num_reviews": len(ids)}, "reviews": [review(i) for i in ids],
                                   "cursor": cursor, "total_matching": 5}})


def test_parse_reviews_fields_and_units():
    rec = S.parse_reviews({"response": {"reviews": [review(1, up=False)]}})[0]
    assert rec["label"] == "Negative" and rec["playtime_hours"] == 2.0 and rec["votes_helpful"] == 1
    assert str(rec["published_at"].year) == "2023"


def test_parse_rejects_unexpected_structure():
    with pytest.raises(S.SteamError):
        S.parse_reviews({"foo": 1})


def test_pagination_uses_new_endpoint_cursor_and_dedups():
    sess = Sess([page([1, 2, 3], "c1"), page([3, 4], "c2"), page([], "c3")])
    res = S.fetch_reviews("730", max_reviews=100, session=sess, sleep=nosleep)
    assert res.df["review_id"].tolist() == ["1", "2", "3", "4"] and res.pages == 3 and res.stopped_reason == "end"
    assert all(u == S.ENDPOINT for u, _ in sess.calls)
    assert sess.calls[0][1]["cursor"] == "*" and sess.calls[1][1]["cursor"] == "c1"
    assert "appreviews" not in sess.calls[0][0] and sess.calls[0][1]["filter"] == 1


def test_max_reviews_bound_and_progress():
    sess, seen = Sess([page(range(1, 101), "c1"), page(range(101, 201), "c2")]), []
    res = S.fetch_reviews("730", max_reviews=150, session=sess, sleep=nosleep, progress=lambda a, b: seen.append((a, b)))
    assert len(res.df) == 150 and res.stopped_reason == "limit" and seen[-1] == (150, 150)


def test_repeated_cursor_stops():
    sess = Sess([page([1], "same"), page([2], "same")])
    res = S.fetch_reviews("730", session=sess, sleep=nosleep)
    assert res.stopped_reason == "repeat_cursor" and len(res.df) == 2


def test_cancel():
    res = S.fetch_reviews("730", session=Sess([]), should_cancel=lambda: True, sleep=nosleep)
    assert res.stopped_reason == "cancelled" and res.df.empty


def test_key_and_date_params_only_when_given():
    sess = Sess([page([], "x")])
    S.fetch_reviews("730", session=sess, sleep=nosleep, api_key="K", date_start=1, date_end=2, review_type="negative")
    p = sess.calls[0][1]
    assert p["key"] == "K" and p["date_range_start"] == 1 and p["review_type"] == 2


@pytest.mark.parametrize("bad", ["abc", "", "-5", "0", "12 3", "1" * 12])
def test_invalid_app_id(bad):
    with pytest.raises(S.SteamError):
        S.validate_app_id(bad)


def test_rate_limit_retries_then_fails():
    sess = Sess([Resp(429)] * 3)
    with pytest.raises(S.SteamRateLimited):
        S.fetch_reviews("730", session=sess, sleep=nosleep)
    assert len(sess.calls) == 3


def test_retry_recovers():
    sess = Sess([Resp(500), requests.ConnectionError("x"), page([1], "")])
    assert len(S.fetch_reviews("730", session=sess, sleep=nosleep).df) == 1


@pytest.mark.parametrize("resp,msg", [(Resp(403), "відмовив"), (Resp(302), "перенаправив"), (Resp(200, bad_json=True), "пошкоджену"),
                                      (Resp(404), "Неочікувана")])
def test_error_mapping(resp, msg):
    with pytest.raises(S.SteamError, match=msg):
        S.fetch_reviews("730", session=Sess([resp]), sleep=nosleep)


def test_network_failure_message():
    with pytest.raises(S.SteamError, match="мережі"):
        S.fetch_reviews("730", session=Sess([requests.Timeout()] * 3), sleep=nosleep)


def test_empty_first_page_is_clear_error():
    with pytest.raises(S.SteamError):
        S.fetch_reviews("730", session=Sess([Resp(200, {"response": {"success": 0}})]), sleep=nosleep)


def test_game_name_failure_returns_none():
    assert S.fetch_game_name("730", session=Sess([requests.ConnectionError()])) is None


@pytest.mark.parametrize("raw,expected", [("730", 730), (" https://store.steampowered.com/app/1145360/Hades/ ", 1145360),
                                          ("store.steampowered.com/app/413150", 413150),
                                          ("https://steamcommunity.com/app/1091500/reviews/", 1091500)])
def test_app_id_from_url(raw, expected):
    assert S.validate_app_id(raw) == expected


def test_pseudonymised_ids_are_stable_and_hide_original():
    import pandas as pd
    df = pd.DataFrame({"review_id": ["123", "456"]})
    a, b = S.pseudonymise_ids(df, 730), S.pseudonymise_ids(df, 730)
    assert a["review_id"].tolist() == b["review_id"].tolist() and "123" not in a["review_id"].tolist()
    assert S.pseudonymise_ids(df, 570)["review_id"].iloc[0] != a["review_id"].iloc[0]


def test_steamid_never_parsed_and_extra_fields_present():
    r = review(1)
    r["author"]["steamid"] = "76561198000000000"
    r.update(votes_funny=2, weighted_vote_score="0.53", steam_purchase=True, written_during_early_access=False)
    rec = S.parse_reviews({"response": {"reviews": [r]}})[0]
    assert "76561198000000000" not in str(rec) and rec["weighted_vote_score"] == 0.53 and rec["early_access"] is False


def test_query_summary_kept_and_key_not_in_params():
    body = {"response": {"query_summary": {"num_reviews": 1, "total_reviews": 10, "total_positive": 7}, "reviews": [review(1)],
                         "cursor": "c1", "total_matching": 10}}
    sess = Sess([Resp(200, body), page([], "c2")])
    res = S.fetch_reviews("730", max_reviews=50, session=sess, sleep=nosleep, api_key="SECRET")
    assert res.query_summary["total_positive"] == 7 and "key" not in res.params and "SECRET" not in str(res.params)
