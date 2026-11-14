"""Small reusable Streamlit building blocks (page header, KPI cards, charts, tables, badges)."""
from __future__ import annotations

from html import escape

import streamlit as st

from . import theme


def inject_css() -> None:
    st.markdown(theme.CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="msa-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def kpis(cards: list[dict]) -> None:
    """cards: [{label, value, sub?, help?, accent?}] rendered as a responsive grid of cards."""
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
    """Vega-Lite chart that fills the container width (new and older Streamlit signatures)."""
    try:
        st.vega_lite_chart(spec, width="stretch")
    except TypeError:
        st.vega_lite_chart(spec, use_container_width=True)


def table(df, column_config: dict | None = None, height: int | None = None) -> None:
    kw = {"hide_index": True}
    if column_config:
        kw["column_config"] = column_config
    if height:
        kw["height"] = height
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def pct_col(label: str, help: str | None = None):
    """Percentage column for 0..1 values (rendered as e.g. 84.5%)."""
    return st.column_config.NumberColumn(label, help=help, format="percent")


def bar_col(label: str, help: str | None = None):
    return st.column_config.ProgressColumn(label, help=help, min_value=0.0, max_value=1.0, format="percent")


def num_col(label: str, fmt: str = "%d", help: str | None = None):
    return st.column_config.NumberColumn(label, help=help, format=fmt)


def text_col(label: str, help: str | None = None, width: str | None = None):
    return st.column_config.TextColumn(label, help=help, width=width)


def sections(options: dict[str, str], key: str) -> str:
    """Section switcher used instead of st.tabs where a section holds charts: only the selected section is rendered,
    so charts are always drawn while visible (Vega charts in initially hidden tabs may stay blank) and hidden
    sections cost nothing. Returns the selected option key."""
    keys = list(options)
    if st.session_state.get(key) not in keys:
        st.session_state[key] = keys[0]
    try:
        v = st.segmented_control("Розділ", keys, format_func=options.get, key=key, label_visibility="collapsed")
    except AttributeError:                       # Streamlit < 1.40
        v = st.radio("Розділ", keys, format_func=options.get, key=key, horizontal=True, label_visibility="collapsed")
    return v if v in keys else keys[0]


def note(text: str) -> None:
    st.caption(text)
