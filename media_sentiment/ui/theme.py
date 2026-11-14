"""Single source of colours and CSS for the Streamlit UI (the base theme lives in .streamlit/config.toml)."""
from __future__ import annotations

PRIMARY = "#4361EE"
PRIMARY_SOFT = "#EEF1FE"
TEXT = "#1F2937"
MUTED = "#6B7280"
BORDER = "#E5E8F0"
SURFACE = "#FFFFFF"
POS = "#2E9E6B"
NEG = "#E0524D"
UNC = "#F2A93B"
NEU = "#9AA5B8"
GREY = "#C3CAD6"

SENTIMENT_COLORS = {"Positive": POS, "Negative": NEG, "Uncertain": UNC, "Neutral": NEU, "Unsupported": GREY}

# Sidebar section headings are attached to the 2nd and 7th navigation entries (see i18n.PAGES order).
CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }}
h1 {{ font-size: 1.85rem !important; font-weight: 700 !important; letter-spacing: -0.01em; color: {TEXT}; }}
h2 {{ font-size: 1.3rem !important; font-weight: 650 !important; }}
h3 {{ font-size: 1.08rem !important; font-weight: 650 !important; }}
footer {{ visibility: hidden; }}

/* page header */
.msa-sub {{ color: {MUTED}; font-size: 0.97rem; margin: -0.6rem 0 1.2rem 0; max-width: 860px; }}

/* KPI cards */
.msa-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 0.2rem 0 1.1rem 0; }}
.msa-kpi {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px 12px 16px;
           border-top: 3px solid var(--accent, {PRIMARY}); box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
.msa-kpi .lbl {{ color: {MUTED}; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
.msa-kpi .val {{ color: {TEXT}; font-size: 1.75rem; font-weight: 700; line-height: 1.25; margin-top: 4px; }}
.msa-kpi .sub {{ color: {MUTED}; font-size: 0.8rem; margin-top: 2px; }}
.msa-kpi .tip {{ cursor: help; color: {MUTED}; font-weight: 500; }}

/* small badges */
.msa-pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
            background: {PRIMARY_SOFT}; color: {PRIMARY}; margin-right: 6px; }}
.msa-pill.pos {{ background: #E6F5EE; color: {POS}; }}
.msa-pill.neg {{ background: #FCEBEA; color: {NEG}; }}
.msa-pill.unc {{ background: #FEF4E4; color: #B7741A; }}
.msa-pill.grey {{ background: #F1F3F7; color: {MUTED}; }}

/* verdict box on the single-review page */
.msa-verdict {{ border-radius: 12px; padding: 16px 18px; border: 1px solid {BORDER}; background: {SURFACE}; }}
.msa-verdict .big {{ font-size: 1.5rem; font-weight: 700; }}

/* action tiles on the home page */
.msa-tile {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px; min-height: 92px; margin-bottom: 8px; }}
.msa-tile .t {{ font-weight: 650; font-size: 1.0rem; color: {TEXT}; }}
.msa-tile .d {{ color: {MUTED}; font-size: 0.86rem; margin-top: 4px; }}

/* sidebar navigation: radio rendered as a menu (Streamlit >= 1.4x DOM: radiogroup > div > label[data-testid=stRadioOption]) */
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 1px; width: 100%; }}
[data-testid="stSidebar"] [role="radiogroup"] > div {{ width: 100%; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{ padding: 7px 10px; border-radius: 8px; margin: 0; width: 100%; cursor: pointer; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: #F2F4FA; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) {{ background: {PRIMARY_SOFT}; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p {{ color: {PRIMARY}; font-weight: 650; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{ font-size: 0.95rem; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2),
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(7) {{ margin-top: 24px; position: relative; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2)::before,
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(7)::before {{
    position: absolute; top: -18px; left: 10px; font-size: 0.68rem; font-weight: 700; letter-spacing: .08em; color: {MUTED}; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2)::before {{ content: "АНАЛІЗ"; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(7)::before {{ content: "ДОСЛІДЖЕННЯ"; }}
.msa-brand {{ font-weight: 750; font-size: 1.15rem; color: {TEXT}; line-height: 1.2; }}
.msa-brand span {{ color: {PRIMARY}; }}
.msa-brand-sub {{ color: {MUTED}; font-size: 0.78rem; margin-bottom: 0.6rem; }}

/* tabs and tables */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
[data-testid="stDataFrame"] {{ border-radius: 10px; }}
[data-testid="stExpander"] details {{ border-radius: 10px; }}
</style>
"""
