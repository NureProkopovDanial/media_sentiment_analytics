from __future__ import annotations

import json

import pandas as pd

from . import i18n as L
from .theme import GREY, MUTED, NEG, NEU, POS, PRIMARY, UNC

SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"
ORANGE = "#F08C2E"
_CONFIG = {"view": {"stroke": None}, "axis": {"labelColor": "#4B5563", "titleColor": MUTED, "titleFontWeight": 600,
                                               "labelFontSize": 12, "titleFontSize": 12, "gridColor": "#EEF0F5"},
           "legend": {"orient": "bottom", "labelLimit": 360, "labelFontSize": 12, "titleFontSize": 12, "titleColor": MUTED},
           "font": "Source Sans Pro, Segoe UI, sans-serif",
           # українська локаль Vega: десяткова кома та українські назви місяців на осях
           "locale": {"number": {"decimal": ",", "thousands": "\u00a0", "grouping": [3], "currency": ["", "\u00a0₴"]},
                      "time": {"dateTime": "%A, %e %B %Y р. %X", "date": "%d.%m.%Y", "time": "%H:%M:%S", "periods": ["AM", "PM"],
                               "days": ["неділя", "понеділок", "вівторок", "середа", "четвер", "пʼятниця", "субота"],
                               "shortDays": ["нд", "пн", "вт", "ср", "чт", "пт", "сб"],
                               "months": ["січень", "лютий", "березень", "квітень", "травень", "червень", "липень", "серпень",
                                          "вересень", "жовтень", "листопад", "грудень"],
                               "shortMonths": ["січ.", "лют.", "бер.", "квіт.", "трав.", "черв.", "лип.", "серп.", "вер.", "жовт.",
                                               "лист.", "груд."]}}}
UK_MONTHS = ["січ.", "лют.", "бер.", "квіт.", "трав.", "черв.", "лип.", "серп.", "вер.", "жовт.", "лист.", "груд."]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _spec(df: pd.DataFrame, height: int | None = None, **kw) -> dict:
    s = {"$schema": SCHEMA, "data": {"values": _records(df)}, "config": _CONFIG, **kw}
    if height:
        s["height"] = height
    return s


PCT = {"format": ".0%"}
AXIS_PCT = {"format": ".0%", "tickCount": 5, "labelFlush": True}


def sentiment_distribution(counts: dict[str, int]) -> dict:
    order = ["Positive", "Negative", "Neutral", "Uncertain", "Unsupported"]
    rows = [{"key": k, "label": L.SENTIMENT_PLURAL.get(k, k), "n": int(v)} for k, v in counts.items() if v]
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame([{"key": "Unsupported", "label": "—", "n": 0}])
    total = max(int(df["n"].sum()), 1)
    df["share"] = df["n"] / total
    keys = [k for k in order if k in set(df["key"])] + [k for k in df["key"] if k not in order]
    colors = [{"Positive": POS, "Negative": NEG, "Uncertain": UNC, "Neutral": NEU}.get(k, GREY) for k in keys]
    labels = [df.set_index("key").loc[k, "label"] for k in keys]
    return _spec(df, height=80 + 36 * len(df), mark={"type": "bar", "cornerRadiusEnd": 4},
                 encoding={"y": {"field": "label", "type": "nominal", "sort": labels, "title": None, "axis": {"labelOverlap": False}},
                           "x": {"field": "n", "type": "quantitative", "title": "Кількість відгуків"},
                           "color": {"field": "label", "type": "nominal", "scale": {"domain": labels, "range": colors}, "legend": None},
                           "tooltip": [{"field": "label", "title": "Клас"}, {"field": "n", "title": "Відгуків"},
                                       {"field": "share", "title": "Частка", **PCT}]})


def probabilities(probs: dict[str, float]) -> dict:
    df = pd.DataFrame([{"label": L.sentiment(k), "key": k, "p": float(v)} for k, v in probs.items()])
    return _spec(df, height=90 + 36 * len(df), mark={"type": "bar", "cornerRadiusEnd": 4},
                 encoding={"y": {"field": "label", "type": "nominal", "title": None, "axis": {"labelOverlap": False}},
                           "x": {"field": "p", "type": "quantitative", "title": "Ймовірність", "scale": {"domain": [0, 1]}, "axis": AXIS_PCT},
                           "color": {"field": "key", "type": "nominal", "legend": None,
                                     "scale": {"domain": ["Positive", "Negative", "Neutral"], "range": [POS, NEG, NEU]}},
                           "tooltip": [{"field": "label", "title": "Клас"}, {"field": "p", "title": "Ймовірність", "format": ".1%"}]})


def trend(t: pd.DataFrame) -> dict:
    """t: period, positive_share, negative_share, n (результат analytics.trends)."""
    d = t.melt(id_vars=["period", "n"], value_vars=["positive_share", "negative_share"], var_name="k", value_name="share")
    d["label"] = d["k"].map({"positive_share": "Позитивні", "negative_share": "Негативні"})
    return _spec(d, height=300, mark={"type": "line", "point": True, "strokeWidth": 2},
                 encoding={"x": {"field": "period", "type": "temporal", "title": None,
                                 "axis": {"format": "%d.%m", "labelAngle": 0, "tickCount": 8}},
                           "y": {"field": "share", "type": "quantitative", "title": "Частка відгуків",
                                 "scale": {"domain": [0, 1]}, "axis": AXIS_PCT},
                           "color": {"field": "label", "type": "nominal", "title": None,
                                     "scale": {"domain": ["Позитивні", "Негативні"], "range": [POS, NEG]}},
                           "tooltip": [{"field": "period", "type": "temporal", "title": "Період"}, {"field": "label", "title": "Клас"},
                                       {"field": "share", "title": "Частка", "format": ".1%"}, {"field": "n", "title": "Відгуків"}]})


def aspect_bars(stats: pd.DataFrame) -> dict:
    s = stats.copy()
    s["aspect_uk"] = s["aspect"].map(L.aspect)
    s["neutral_share"] = (1 - s["positive_share"] - s["negative_share"]).clip(lower=0)
    order = list(s.sort_values("mentions", ascending=False)["aspect_uk"])
    d = s.melt(id_vars=["aspect_uk", "mentions", "reliable"], value_vars=["positive_share", "neutral_share", "negative_share"],
               var_name="k", value_name="share")
    d["label"] = d["k"].map({"positive_share": "Позитивні", "neutral_share": "Нейтральні", "negative_share": "Негативні"})
    d["rel"] = d["reliable"].map({True: "так", False: "ні (мало згадок)"})
    return _spec(d, height=110 + 32 * len(order), mark={"type": "bar"},
                 encoding={"y": {"field": "aspect_uk", "type": "nominal", "sort": order, "title": None,
                                 "axis": {"labelOverlap": False, "labelLimit": 220}},
                           "x": {"field": "share", "type": "quantitative", "stack": "normalize", "title": "Розподіл оцінок серед відгуків, що згадують аспект",
                                 "axis": AXIS_PCT},
                           "color": {"field": "label", "type": "nominal", "title": None,
                                     "scale": {"domain": ["Позитивні", "Нейтральні", "Негативні"], "range": [POS, NEU, NEG]}},
                           "order": {"field": "k", "sort": "descending"},
                           "opacity": {"condition": {"test": "datum.rel == 'так'", "value": 1}, "value": 0.45},
                           "tooltip": [{"field": "aspect_uk", "title": "Аспект"}, {"field": "label", "title": "Оцінка"},
                                       {"field": "share", "title": "Частка", "format": ".0%"},
                                       {"field": "mentions", "title": "Відгуків зі згадкою"}, {"field": "rel", "title": "Надійно"}]})


def heatmap(long: pd.DataFrame, value: str, title: str, min_n: int, scheme: str = "reds") -> dict:
    """long: game, aspect, mentions, <value>; клітинки з менш ніж min_n згадками – сірі з «–»."""
    d = long[["game", "aspect", "mentions", value]].copy()
    d["aspect_uk"] = d["aspect"].map(L.aspect)
    d["ok"] = d["mentions"] >= min_n
    d["v"] = d[value].where(d["ok"])
    d["txt"] = [f"{v:.0%}" if ok and pd.notna(v) else "–" for v, ok in zip(d[value], d["ok"])]
    base = {"x": {"field": "aspect_uk", "type": "nominal", "title": None,
                  "axis": {"labelAngle": -35, "labelLimit": 200, "labelOverlap": False, "labelFontSize": 11}},
            "y": {"field": "game", "type": "nominal", "title": None, "axis": {"labelOverlap": False}}}
    return _spec(d, height=180 + 36 * d["game"].nunique(), title={"text": title, "fontSize": 13, "anchor": "start", "color": MUTED},
                 layer=[{"mark": {"type": "rect", "cornerRadius": 3, "stroke": "white", "strokeWidth": 2},
                         "encoding": {**base,
                                      "color": {"condition": {"test": "datum.v === null", "value": "#F1F3F7"},
                                                "field": "v", "type": "quantitative", "title": None,
                                                "scale": {"scheme": scheme, **({"domain": [0, 1]} if value != "coverage" else {})},
                                                "legend": {"format": ".0%", "orient": "right"}},
                                      "tooltip": [{"field": "game", "title": "Гра"}, {"field": "aspect_uk", "title": "Аспект"},
                                                  {"field": value, "title": "Значення", "format": ".1%"},
                                                  {"field": "mentions", "title": "Відгуків зі згадкою"}]}},
                        {"mark": {"type": "text", "fontSize": 11},
                         "encoding": {**base, "text": {"field": "txt"},
                                      "color": {"condition": {"test": "datum.v > 0.55", "value": "white"}, "value": "#374151"}}}])


def recommend_vs_text(over: pd.DataFrame) -> dict:
    rows = []
    for _, r in over.iterrows():
        if pd.notna(r.get("recommended_share")):
            rows.append({"game": r["game"], "what": "Рекомендації Steam", "v": r["recommended_share"],
                         "lo": r.get("recommended_ci_low"), "hi": r.get("recommended_ci_high")})
        if pd.notna(r.get("text_positive_share_of_classified")):
            rows.append({"game": r["game"], "what": "Класифікатор тексту: позитивні", "v": r["text_positive_share_of_classified"],
                         "lo": r.get("text_positive_ci_low"), "hi": r.get("text_positive_ci_high")})
    d = pd.DataFrame(rows)
    order = list(over.sort_values("recommended_share" if "recommended_share" in over else "game")["game"])
    enc_y = {"field": "game", "type": "nominal", "sort": order, "title": None, "axis": {"labelOverlap": False}}
    col = {"field": "what", "type": "nominal", "title": None,
           "scale": {"domain": ["Рекомендації Steam", "Класифікатор тексту: позитивні"], "range": [POS, PRIMARY]}}
    return _spec(d, height=110 + 44 * len(order),
                 layer=[{"mark": {"type": "rule", "strokeWidth": 2, "opacity": 0.6},
                         "encoding": {"y": enc_y, "yOffset": {"field": "what"}, "x": {"field": "lo", "type": "quantitative"},
                                      "x2": {"field": "hi"}, "color": col}},
                        {"mark": {"type": "point", "filled": True, "size": 70},
                         "encoding": {"y": enc_y, "yOffset": {"field": "what"},
                                      "x": {"field": "v", "type": "quantitative", "title": "Частка (95 % довірчий інтервал)",
                                            "scale": {"domain": [0, 1]}, "axis": AXIS_PCT}, "color": col,
                                      "tooltip": [{"field": "game", "title": "Гра"}, {"field": "what", "title": "Показник"},
                                                  {"field": "v", "title": "Частка", "format": ".1%"},
                                                  {"field": "lo", "title": "ДІ від", "format": ".1%"},
                                                  {"field": "hi", "title": "ДІ до", "format": ".1%"}]}}])


def model_comparison(summary: pd.DataFrame, metric: str = "macro_f1", title: str = "Macro-F1") -> dict:
    d = summary[["model", "split", f"{metric}_mean", f"{metric}_std"]].copy()
    d.columns = ["model", "split", "mean", "std"]
    d["std"] = d["std"].fillna(0)
    d["lo"], d["hi"] = d["mean"] - d["std"], d["mean"] + d["std"]
    d["model_uk"] = d["model"].map(L.model)
    d["split_uk"] = d["split"].map(L.SPLIT)
    order = list(dict.fromkeys(d["model_uk"]))
    col = {"field": "split_uk", "type": "nominal", "title": None,
           "scale": {"domain": [L.SPLIT["random"], L.SPLIT["logo"]], "range": [PRIMARY, ORANGE]}}
    x = {"field": "model_uk", "type": "nominal", "sort": order, "title": None, "axis": {"labelAngle": 0, "labelLimit": 140}}
    return _spec(d, height=280,
                 layer=[{"mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
                         "encoding": {"x": x, "xOffset": {"field": "split_uk"},
                                      "y": {"field": "mean", "type": "quantitative", "title": title, "scale": {"domain": [0, 1]}},
                                      "color": col,
                                      "tooltip": [{"field": "model_uk", "title": "Модель"}, {"field": "split_uk", "title": "Схема"},
                                                  {"field": "mean", "title": "Середнє", "format": ".3f"},
                                                  {"field": "std", "title": "Ст. відхилення", "format": ".3f"}]}},
                        {"mark": {"type": "rule", "color": "#374151"},
                         "encoding": {"x": x, "xOffset": {"field": "split_uk"}, "y": {"field": "lo", "type": "quantitative"},
                                      "y2": {"field": "hi"}}}])


def per_game_shift(paired: pd.DataFrame) -> dict:
    d = paired.rename(columns={"random": "Випадковий поділ", "logo": "Нова гра"})
    order = list(d.sort_values("Нова гра")["game"])
    m = d.melt(id_vars=["game"], value_vars=["Випадковий поділ", "Нова гра"], var_name="s", value_name="f1")
    y = {"field": "game", "type": "nominal", "sort": order, "title": None, "axis": {"labelOverlap": False}}
    return _spec(m, height=50 + 34 * len(order),
                 layer=[{"mark": {"type": "line", "color": GREY}, "encoding": {"y": y, "x": {"field": "f1", "type": "quantitative"},
                                                                                "detail": {"field": "game"}}},
                        {"mark": {"type": "point", "filled": True, "size": 80},
                         "encoding": {"y": y, "x": {"field": "f1", "type": "quantitative", "title": "Macro-F1", "scale": {"zero": False}},
                                      "color": {"field": "s", "type": "nominal", "title": None,
                                                "scale": {"domain": ["Випадковий поділ", "Нова гра"], "range": [PRIMARY, ORANGE]}},
                                      "tooltip": [{"field": "game", "title": "Гра"}, {"field": "s", "title": "Схема"},
                                                  {"field": "f1", "title": "Macro-F1", "format": ".3f"}]}}])


def confusion(cm: list[list[int]], classes: list[str], title: str = "") -> dict:
    rows = [{"t": L.sentiment(classes[i]), "p": L.sentiment(classes[j]), "n": int(cm[i][j])}
            for i in range(len(classes)) for j in range(len(classes))]
    d = pd.DataFrame(rows)
    mx = max(int(d["n"].max()), 1)
    enc = {"x": {"field": "p", "type": "nominal", "title": "Прогноз", "axis": {"labelAngle": 0}},
           "y": {"field": "t", "type": "nominal", "title": "Істинний клас", "axis": {"labelAngle": 0}}}
    return _spec(d, height=300, title={"text": title, "fontSize": 12, "anchor": "start", "color": MUTED},
                 layer=[{"mark": {"type": "rect", "cornerRadius": 3},
                         "encoding": {**enc, "color": {"field": "n", "type": "quantitative", "scale": {"scheme": "blues"}, "legend": None},
                                      "tooltip": [{"field": "t", "title": "Істинний"}, {"field": "p", "title": "Прогноз"},
                                                  {"field": "n", "title": "Відгуків"}]}},
                        {"mark": {"type": "text", "fontSize": 13, "fontWeight": 600},
                         "encoding": {**enc, "text": {"field": "n"},
                                      "color": {"condition": {"test": f"datum.n > {mx * 0.6}", "value": "white"}, "value": "#1F2937"}}}])


def aspect_f1(per: pd.DataFrame) -> dict:
    d = per[["method", "aspect", "f1", "precision", "recall", "support"]].copy()
    d["aspect_uk"] = d["aspect"].map(L.aspect)
    d["method_uk"] = d["method"].map(L.method_e2)
    methods = list(dict.fromkeys(d["method_uk"]))
    return _spec(d, height=260, mark={"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
                 encoding={"x": {"field": "aspect_uk", "type": "nominal", "title": None, "axis": {"labelAngle": 0}},
                           "xOffset": {"field": "method_uk", "type": "nominal", "scale": {"domain": methods}},
                           "y": {"field": "f1", "type": "quantitative", "title": "F1", "scale": {"domain": [0, 1]}},
                           "color": {"field": "method_uk", "type": "nominal", "title": None,
                                     "scale": {"domain": methods, "range": [GREY, PRIMARY, ORANGE, POS][:len(methods)]}},
                           "tooltip": [{"field": "aspect_uk", "title": "Аспект"}, {"field": "method_uk", "title": "Метод"},
                                       {"field": "f1", "title": "F1", "format": ".3f"}, {"field": "precision", "title": "Precision", "format": ".3f"},
                                       {"field": "recall", "title": "Recall", "format": ".3f"}, {"field": "support", "title": "Відгуків з аспектом"}]})


def monthly(mon: pd.DataFrame) -> dict:
    """Кількість відгуків вибірки за місяцями: згруповані стовпці з українськими назвами місяців."""
    d = mon.copy()
    m = pd.to_datetime(d["month"], errors="coerce")
    d["m"] = [f"{UK_MONTHS[x.month - 1]} {x.year}" if pd.notna(x) else "—" for x in m]
    order = [f"{UK_MONTHS[x.month - 1]} {x.year}" for x in (pd.Timestamp(v) for v in sorted(m.dropna().unique()))]
    return _spec(d, height=320, mark={"type": "bar", "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
                 encoding={"x": {"field": "m", "type": "ordinal", "sort": order, "title": None, "axis": {"labelAngle": 0}},
                           "xOffset": {"field": "game", "type": "nominal"},
                           "y": {"field": "reviews", "type": "quantitative", "title": "Відгуків у вибірці"},
                           "color": {"field": "game", "type": "nominal", "title": None, "legend": {"columns": 4, "labelLimit": 200}},
                           "tooltip": [{"field": "game", "title": "Гра"}, {"field": "m", "title": "Місяць"},
                                       {"field": "reviews", "title": "Відгуків"}]})