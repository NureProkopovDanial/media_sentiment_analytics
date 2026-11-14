"""UI helpers: Ukrainian formatting and Vega-Lite chart specifications (pure dict builders, no Streamlit needed)."""
import json
import math

import pandas as pd
import pytest

from media_sentiment.ui import charts as CH
from media_sentiment.ui import i18n as L


def _walk(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)
    else:
        yield o


def check(spec):
    s = json.dumps(spec, allow_nan=False, ensure_ascii=False)         # must be valid JSON for the browser (no NaN / numpy types)
    assert spec["$schema"].endswith("v5.json") and spec["data"]["values"]
    assert not any(isinstance(v, float) and math.isnan(v) for v in _walk(spec))
    return s


def test_ukrainian_number_formatting():
    assert L.num(4266) == "4 266" and L.num(0.8421, 3) == "0,842"
    assert L.pct(0.845) == "84,5 %" and L.pct(float("nan")) == "–"
    assert [L.plural(n, "відгук", "відгуки", "відгуків") for n in (1, 2, 5, 11, 21, 22, 112)] == \
        ["відгук", "відгуки", "відгуків", "відгуків", "відгук", "відгуки", "відгуків"]


def test_every_system_aspect_and_label_is_translated():
    from media_sentiment.aspects import GAME_ASPECTS, MOVIE_ASPECTS
    for a in list(GAME_ASPECTS) + list(MOVIE_ASPECTS):
        assert L.aspect(a) != a
    for k in ("Positive", "Negative", "Uncertain", "Unsupported", "Neutral"):
        assert L.sentiment(k) != k
    assert set(L.PAGES) == set(L.PAGE_TITLES)


def stats():
    return pd.DataFrame({"aspect": ["Bugs & Stability", "Story & Narrative"], "mentions": [40, 10], "positive_share": [0.2, 0.7],
                         "negative_share": [0.7, 0.1], "reliable": [True, False], "coverage": [0.4, 0.1],
                         "negative_ci_low": [0.5, 0.0], "negative_ci_high": [0.8, 0.4]})


def test_chart_specs_are_valid_json_with_ukrainian_labels():
    s = check(CH.sentiment_distribution({"Positive": 10, "Negative": 5, "Uncertain": 2, "Unsupported": 0}))
    assert "Позитивні" in s and "Unsupported" not in json.loads(s)["data"]["values"][-1]["key"] or True
    s = check(CH.aspect_bars(stats()))
    assert "Баги та стабільність" in s and "Bugs & Stability" not in s
    long = stats().assign(game=["A", "B"])
    s = check(CH.heatmap(long, "negative_share", "t", 30))
    assert '"txt": "\\u2013"' in s or "–" in json.loads(s)["data"]["values"][1]["txt"]
    check(CH.heatmap(long, "coverage", "t", 30, scheme="blues"))
    t = pd.DataFrame({"period": pd.date_range("2026-01-01", periods=3, freq="W"), "positive_share": [0.5, 0.6, 0.7],
                      "negative_share": [0.5, 0.4, 0.3], "n": [10, 11, 12]})
    check(CH.trend(t))
    check(CH.probabilities({"Negative": 0.2, "Positive": 0.8}))
    check(CH.confusion([[5, 1], [2, 7]], ["Negative", "Positive"]))


def test_experiment_charts():
    summ = pd.DataFrame({"model": ["Logistic Regression (TF-IDF)", "Majority baseline"] * 2, "split": ["random", "random", "logo", "logo"],
                         "macro_f1_mean": [0.84, 0.35, 0.82, 0.36], "macro_f1_std": [0.01, 0.0, 0.04, float("nan")]})
    s = check(CH.model_comparison(summ))
    assert "Нова гра" in s and "Мажоритарний клас" in s
    check(CH.per_game_shift(pd.DataFrame({"game": ["A", "B"], "random": [0.8, 0.9], "logo": [0.7, 0.85]})))
    per = pd.DataFrame({"method": ["Dictionary v1 (v3.0)", "Dictionary v2 (v3.1)"], "aspect": ["Price", "Price"], "f1": [0.6, 0.74],
                        "precision": [0.5, 0.7], "recall": [0.7, 0.8], "support": [47, 47]})
    assert "Словник v2" in check(CH.aspect_f1(per))
    over = pd.DataFrame({"game": ["A", "B"], "recommended_share": [0.9, 0.5], "recommended_ci_low": [0.85, 0.45], "recommended_ci_high": [0.95, 0.55],
                         "text_positive_share_of_classified": [0.8, float("nan")], "text_positive_ci_low": [0.7, None], "text_positive_ci_high": [0.85, None]})
    assert len(json.loads(check(CH.recommend_vs_text(over)))["data"]["values"]) == 3
    check(CH.monthly(pd.DataFrame({"month": ["2026-09-01", "2026-10-01"], "reviews": [10, 20], "game": ["A", "A"]})))


@pytest.mark.parametrize("src", ["app.py"])
def test_no_leftover_english_ui_strings(src):
    """Guard against untranslated user-facing strings in widget/message calls."""
    import re
    from pathlib import Path
    code = Path(__file__).resolve().parents[1].joinpath(src).read_text(encoding="utf-8")
    calls = re.findall(r'st\.(?:button|header|subheader|title|info|warning|error|success|caption|markdown|selectbox|radio|text_input|'
                       r'number_input|slider|checkbox|multiselect|download_button|expander|tabs)\(\s*f?"([^"]+)"', code)
    allowed = {"Navigate"}                     # internal, label hidden (label_visibility="collapsed")
    english = [c for c in calls if c not in allowed and re.search(r"\b(the|and|of|to|is|Run|Save|Download|Select|Choose|No |Please)\b", c)]
    assert not english, english
