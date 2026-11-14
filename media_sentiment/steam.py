"""Steam review retrieval via the official IUserReviewsService/GetAppReviews/v1 Web API.

Documented in Valve's Steamworks docs (partner.steamgames.com/doc/webapi/IUserReviewsService):
  GET https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/
  key optional (an app-associated key raises the rate limit), cursor pagination, num_per_page <= 100,
  integer enums for filter / review_type / purchase_type, languages as array, playtime values in MINUTES.

LIVE CHECK (2026-11-12, from a normal browser, no key): the endpoint returned HTTP 200 with
{"response": {"query_summary", "reviews", "cursor", "total_matching"}} for 12 app ids; review objects carry
recommendationid, author{steamid, playtime_*}, language, review, timestamp_created/updated, voted_up, votes_up,
votes_funny, weighted_vote_score, comment_count, steam_purchase, received_for_free, written_during_early_access,
primarily_steam_deck, refunded. The legacy store.steampowered.com/appreviews/<id>?json=1 URL redirected to the
store front page (no JSON) and is therefore not used.

Privacy: the author's steamid is never read or stored. Review ids can be pseudonymised (see `pseudonymise_ids`)
before data is saved or exported.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd
import requests

from .config import get_logger, get_settings

log = get_logger("steam")
ENDPOINT = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
STORE_DETAILS = "https://store.steampowered.com/api/appdetails"
FILTER = {"recent": 1, "updated": 2, "helpful": 0, "funny": 3}
REVIEW_TYPE = {"all": 0, "positive": 1, "negative": 2}
PURCHASE_TYPE = {"steam": 0, "all": 1, "non_steam": 2}


class SteamError(RuntimeError):
    """User-facing Steam API problem."""


class SteamRateLimited(SteamError):
    pass


@dataclass
class FetchResult:
    df: pd.DataFrame
    pages: int
    stopped_reason: str          # "limit", "end", "repeat_cursor", "cancelled"
    total_matching: int | None
    query_summary: dict | None = None
    params: dict | None = None


_URL_RE = re.compile(r"(?:store\.steampowered\.com|steamcommunity\.com)/app/(\d+)", re.I)


def validate_app_id(app_id: str) -> int:
    """Accepts a numeric App ID or a Steam store / community URL such as
    https://store.steampowered.com/app/1145360/Hades/ ."""
    s = str(app_id).strip()
    m = _URL_RE.search(s)
    if m:
        s = m.group(1)
    if not s.isdigit() or not (0 < int(s) < 2**32):
        raise SteamError("Введіть App ID гри (наприклад, 730) або посилання на сторінку Steam, як-от https://store.steampowered.com/app/730/.")
    return int(s)


def pseudonymise_ids(df: pd.DataFrame, appid: int | str) -> pd.DataFrame:
    """Replace Steam recommendation ids with a salted hash (stable for the same app+review, not reversible to a URL)."""
    out = df.copy()
    out["review_id"] = [hashlib.sha1(f"msa:{appid}:{r}".encode()).hexdigest()[:16] for r in out["review_id"]]
    return out


def _get(session: requests.Session, url: str, params: dict, *, sleep: Callable[[float], None] = time.sleep) -> dict:
    s = get_settings()
    delay = 1.0
    for attempt in range(1, s.http_max_retries + 1):
        try:
            r = session.get(url, params=params, timeout=s.http_timeout_s)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == s.http_max_retries:
                raise SteamError(f"Помилка мережі під час звернення до Steam: {type(exc).__name__}.") from exc
            sleep(delay)
            delay *= 2
            continue
        if r.status_code == 429:
            if attempt == s.http_max_retries:
                raise SteamRateLimited("Steam тимчасово обмежив кількість запитів (HTTP 429). Зачекайте кілька хвилин або задайте STEAM_API_KEY "
                                       "для вищого ліміту.")
            sleep(float(r.headers.get("Retry-After", delay)) if str(r.headers.get("Retry-After", "")).isdigit() else delay)
            delay *= 2
            continue
        if r.status_code in (301, 302, 303, 307, 308):
            raise SteamError("Steam перенаправив запит замість відповіді JSON (можливо, змінився API).")
        if r.status_code in (401, 403):
            raise SteamError(f"Steam відмовив у доступі (HTTP {r.status_code}). Перевірте ключ API або завантажте CSV/JSON.")
        if r.status_code >= 500:
            if attempt == s.http_max_retries:
                raise SteamError(f"Помилка сервера Steam (HTTP {r.status_code}). Спробуйте пізніше.")
            sleep(delay)
            delay *= 2
            continue
        if r.status_code != 200:
            raise SteamError(f"Неочікувана відповідь Steam (HTTP {r.status_code}).")
        try:
            return r.json()
        except ValueError as exc:
            raise SteamError("Steam повернув пошкоджену відповідь (не JSON).") from exc
    raise SteamError("Не вдалося виконати запит до Steam.")


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_reviews(payload: dict) -> list[dict]:
    """Convert one GetAppReviews page into canonical records. Tolerates the response being wrapped in 'response'."""
    body = payload.get("response", payload)
    if not isinstance(body, dict) or "reviews" not in body and "query_summary" not in body:
        raise SteamError("Неочікувана структура відповіді Steam (немає 'reviews').")
    out = []
    for r in body.get("reviews", []) or []:
        a = r.get("author", {}) or {}
        pt = a.get("playtime_at_review", a.get("playtime_forever", 0)) or 0
        out.append({
            "review_id": str(r.get("recommendationid", "")),
            "text": r.get("review", "") or "",
            "label": "Positive" if r.get("voted_up") else "Negative",
            "published_at": pd.to_datetime(r.get("timestamp_created"), unit="s", utc=True, errors="coerce"),
            "playtime_hours": round(pt / 60.0, 2),
            "votes_helpful": r.get("votes_up"),
            "votes_funny": r.get("votes_funny"),
            "weighted_vote_score": _num(r.get("weighted_vote_score")),
            "playtime_forever_hours": round((a.get("playtime_forever", 0) or 0) / 60.0, 2),
            "steam_purchase": r.get("steam_purchase"),
            "received_for_free": r.get("received_for_free"),
            "early_access": r.get("written_during_early_access"),
            "updated_at": pd.to_datetime(r.get("timestamp_updated"), unit="s", utc=True, errors="coerce"),
            "language": r.get("language"),
        })
    return out


def fetch_reviews(app_id: str, *, max_reviews: int = 500, review_type: str = "all", language: str = "english",
                  filter_name: str = "recent", date_start: int | None = None, date_end: int | None = None,
                  api_key: str | None = None, include_review_bombs: bool = False,
                  progress: Callable[[int, int], None] | None = None,
                  should_cancel: Callable[[], bool] | None = None, session: requests.Session | None = None,
                  sleep: Callable[[float], None] = time.sleep, pause_s: float = 0.4) -> FetchResult:
    """Cursor-paginated retrieval bounded by `max_reviews`. Duplicates across pages are dropped by recommendation id."""
    appid = validate_app_id(app_id)
    max_reviews = max(1, min(int(max_reviews), 5000))
    session = session or requests.Session()
    params: dict = {"appid": appid, "filter": FILTER[filter_name], "review_type": REVIEW_TYPE[review_type],
                    "purchase_type": PURCHASE_TYPE["all"], "num_per_page": 100, "cursor": "*",
                    "filter_offtopic_activity": 0 if include_review_bombs else 1, "languages[0]": language}
    if date_start and date_end:
        params.update(date_range_start=int(date_start), date_range_end=int(date_end))
    if api_key:
        params["key"] = api_key
    records: dict[str, dict] = {}
    seen_cursors: set[str] = set()
    pages, total, reason, summary = 0, None, "end", None
    while len(records) < max_reviews:
        if should_cancel and should_cancel():
            reason = "cancelled"
            break
        payload = _get(session, ENDPOINT, params, sleep=sleep)
        body = payload.get("response", payload)
        if body.get("success") == 0 or (body.get("query_summary") is None and not body.get("reviews")):
            if pages == 0:
                raise SteamError("Steam не повернув даних для цього App ID (перевірте ID і фільтри).")
        pages += 1
        if total is None:
            total = body.get("total_matching")
        if summary is None and isinstance(body.get("query_summary"), dict) and "total_reviews" in body["query_summary"]:
            summary = body["query_summary"]
        page = parse_reviews(payload)
        if not page:
            reason = "end"
            break
        for rec in page:
            records.setdefault(rec["review_id"], rec)
        if progress:
            progress(min(len(records), max_reviews), max_reviews)
        cur = body.get("cursor")
        if not cur or cur in seen_cursors:
            reason = "repeat_cursor" if cur else "end"
            break
        seen_cursors.add(cur)
        params["cursor"] = cur
        if len(records) >= max_reviews:
            reason = "limit"
            break
        sleep(pause_s)
    df = pd.DataFrame(list(records.values())[:max_reviews])
    safe_params = {k: v for k, v in params.items() if k not in ("key", "cursor")}
    return FetchResult(df, pages, reason, total, summary, safe_params)


def fetch_game_name(app_id: str, session: requests.Session | None = None) -> str | None:
    """Best-effort store lookup of the game name; returns None on any failure (name is cosmetic)."""
    try:
        r = (session or requests).get(STORE_DETAILS, params={"appids": validate_app_id(app_id)},
                                      timeout=get_settings().http_timeout_s)
        data = r.json().get(str(app_id).strip(), {})
        return data.get("data", {}).get("name") if data.get("success") else None
    except (requests.RequestException, ValueError, SteamError):
        return None
