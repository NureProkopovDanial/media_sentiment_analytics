"""Safe review filtering helpers (literal text search by default; optional validated regex)."""
from __future__ import annotations

import re

import pandas as pd

MAX_REGEX_LEN = 200


class FilterError(ValueError):
    pass


def search_text(df: pd.DataFrame, query: str, column: str = "text", *, regex: bool = False, case: bool = False) -> pd.DataFrame:
    """Literal substring match by default, so characters like ( [ * + ? never raise or change meaning.
    With regex=True the pattern is validated first and an invalid/oversized pattern raises FilterError."""
    q = (query or "").strip()
    if not q:
        return df
    if regex:
        if len(q) > MAX_REGEX_LEN:
            raise FilterError(f"Регулярний вираз довший за {MAX_REGEX_LEN} символів.")
        try:
            re.compile(q)
        except re.error as exc:
            raise FilterError(f"Некоректний регулярний вираз: {exc}") from exc
    return df[df[column].astype(str).str.contains(q, case=case, regex=regex, na=False)]


def paginate(df: pd.DataFrame, page: int, page_size: int) -> tuple[pd.DataFrame, int]:
    pages = max(1, (len(df) - 1) // page_size + 1)
    page = min(max(1, page), pages)
    return df.iloc[(page - 1) * page_size: page * page_size], pages


def filter_run_frame(frame: pd.DataFrame, *, sentiments: list[str] | None = None, date_range: tuple | None = None,
                     review_ids: set[str] | None = None, min_conf: float | None = None) -> pd.DataFrame:
    """Filter ONE run's frame. `date_range` uses real publication timestamps; rows without a timestamp are excluded
    only when a date filter is applied."""
    out = frame
    if sentiments:
        out = out[out["predicted"].isin(sentiments)]
    if date_range and date_range[0] is not None and date_range[1] is not None:
        start = pd.Timestamp(date_range[0], tz="UTC")
        end = pd.Timestamp(date_range[1], tz="UTC") + pd.Timedelta(days=1)
        out = out[(out["published_at"] >= start) & (out["published_at"] < end)]
    if review_ids is not None:
        out = out[out["review_id"].isin(review_ids)]
    if min_conf is not None:
        out = out[out["confidence"].fillna(0) >= min_conf]
    return out
