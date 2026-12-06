from __future__ import annotations

from html import escape

import pandas as pd

import streamlit as st

from . import theme


def inject_css() -> None:
    st.markdown(theme.CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="msa-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def kpis(cards: list[dict]) -> None:
    """cards: [{label, value, sub?, help?, accent?}]."""
    html = ['<div class="msa-kpis">']
    for c in cards:
        tip = f' <span class="tip" title="{escape(c["help"])}">ⓘ</span>' if c.get("help") else ""
        accent = f' style="--accent:{c["accent"]}"' if c.get("accent") else ""
        sub = f'<div class="sub">{escape(str(c["sub"]))}</div>' if c.get("sub") else ""
        html.append(f'<div class="msa-kpi"{accent}><div class="lbl">{escape(c["label"])}{tip}</div>'
                    f'<div class="val">{escape(str(c["value"]))}</div>{sub}</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def pill(text: str, kind: str = "") -> str:
    return f'<span class="msa-pill {kind}">{escape(text)}</span>'


SENT_PILL = {"Positive": "pos", "Negative": "neg", "Uncertain": "unc", "Unsupported": "grey", "Neutral": "grey"}


def chart(spec: dict) -> None:
    try:
        st.vega_lite_chart(spec, width="stretch")
    except TypeError:
        st.vega_lite_chart(spec, use_container_width=True)


class _DecimalCol(dict):
    """Числова колонка з дробовою частиною. Значення лишаються числами (сортування в таблиці працює правильно), округлюються
    до потрібної кількості знаків і показуються в локальному форматі браузера (0,842), а не printf-форматом з крапкою."""

    def __init__(self, label: str, digits: int, help: str | None):
        super().__init__()
        self.label, self.digits, self.help = label, digits, help


def table(df, column_config: dict | None = None, height: int | None = None) -> None:
    kw = {"hide_index": True}
    if column_config:
        column_config = dict(column_config)
        dec = {c: v for c, v in column_config.items() if isinstance(v, _DecimalCol) and c in getattr(df, "columns", [])}
        if dec:
            df = df.copy()
            for c, v in dec.items():
                df[c] = pd.to_numeric(df[c], errors="coerce").round(v.digits)
                column_config[c] = st.column_config.NumberColumn(v.label, help=v.help, format="localized")
        column_config = {c: v for c, v in column_config.items() if not isinstance(v, _DecimalCol)}
        kw["column_config"] = column_config
    if height:
        kw["height"] = height
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def pct_col(label: str, help: str | None = None):
    return st.column_config.NumberColumn(label, help=help, format="percent")


def bar_col(label: str, help: str | None = None):
    return st.column_config.ProgressColumn(label, help=help, min_value=0.0, max_value=1.0, format="percent")


def num_col(label: str, fmt: str = "%d", help: str | None = None):
    import re
    m = re.fullmatch(r"%\.([1-3])f", fmt)
    if m:
        return _DecimalCol(label, int(m.group(1)), help)
    return st.column_config.NumberColumn(label, help=help, format=fmt)


def text_col(label: str, help: str | None = None, width: str | None = None):
    return st.column_config.TextColumn(label, help=help, width=width)


def sections(options: dict[str, str], key: str) -> str:
    """Перемикач розділів замість st.tabs: малюється лише вибраний розділ (графіки Vega у прихованих
    вкладках можуть лишатися порожніми). Повертає ключ вибраного розділу."""
    keys = list(options)
    if st.session_state.get(key) not in keys:
        st.session_state[key] = keys[0]
    try:
        v = st.segmented_control("Розділ", keys, format_func=options.get, key=key, label_visibility="collapsed")
    except AttributeError:  # Streamlit < 1.40
        v = st.radio("Розділ", keys, format_func=options.get, key=key, horizontal=True, label_visibility="collapsed")
    return v if v in keys else keys[0]


def note(text: str) -> None:
    st.caption(text)
