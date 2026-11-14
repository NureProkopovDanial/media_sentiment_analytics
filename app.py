"""Media Sentiment Analytics - Streamlit research workbench.

Run:  streamlit run app.py
Navigation (sidebar): Start | Single review | Data import | Datasets & runs | Overview | Aspect analytics |
                      Game comparison | Experiments | Benchmarking | Annotation | Reports & export | Methodology
All heavy work (parsing, training, analysis, API calls) starts only from an explicit button press and is persisted in
SQLite; widget changes (filters, selections) only re-read stored results.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from media_sentiment import analytics as A
from media_sentiment import annotation as N
from media_sentiment import datasets as D
from media_sentiment import experiments as X
from media_sentiment import plots as P
from media_sentiment import models as M
from media_sentiment import report as R
from media_sentiment import steam as S
from media_sentiment.analysis import run_analysis
from media_sentiment.aspects import PROFILES, analyse_aspects, make_profile
from media_sentiment.config import get_logger, get_settings
from media_sentiment.devfixture import synthetic_reviews
from media_sentiment.explain import explain_local
from media_sentiment.filtering import FilterError, filter_run_frame, paginate, search_text
from media_sentiment.lexicon import get_scorer, scorer_status
from media_sentiment.storage import Store, StorageError

log = get_logger("app")
st.set_page_config(page_title="Media Sentiment Analytics", page_icon="📊", layout="wide")


def _secrets_to_env() -> None:
    """Streamlit Cloud passes configuration as secrets; expose MSA_* / STEAM_API_KEY to get_settings() via env."""
    try:
        items = dict(st.secrets)
    except Exception:  # noqa: BLE001  no secrets file locally
        return
    for k, v in items.items():
        if (k.startswith("MSA_") or k == "STEAM_API_KEY") and isinstance(v, (str, int, float)):
            os.environ.setdefault(k, str(v))


_secrets_to_env()

PAGES = ["Start", "Single review", "Data import", "Datasets & runs", "Overview", "Aspect analytics", "Game comparison",
         "Experiments", "Benchmarking", "Annotation", "Reports & export", "Methodology"]
SAMPLES = {
    "Positive game": "The graphics are stunning and the gameplay is incredibly satisfying.",
    "Negative game": "Constant crashes and terrible servers, it is unplayable.",
    "Mixed game": "The story is great but the performance is awful and the price is too high.",
    "Movie": "The acting was superb but the pacing dragged and the ending was disappointing.",
}


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store() -> Store:
    return Store()


@st.cache_resource(show_spinner="Loading model...")
def load_pipe(model_id: str):
    return M.load_model(model_id)


def get_predictor(model_id: str, threshold: float | None = None) -> M.Predictor:
    pipe, meta = load_pipe(model_id)
    return M.Predictor(pipe, meta, threshold)


def steam_key() -> str | None:
    """API key from environment or Streamlit secrets only; never stored or logged."""
    key = os.environ.get(get_settings().steam_api_key_env)
    if key:
        return key
    try:
        return st.secrets.get(get_settings().steam_api_key_env)
    except Exception:  # noqa: BLE001  - st.secrets raises different errors when no secrets file exists
        return None


@st.cache_data(ttl=3600, show_spinner="Fetching reviews from Steam...", max_entries=32)
def cached_steam_fetch(appid: str, max_n: int, rtype: str, lang: str, fname: str, ds_, de_, key):
    """Identical requests within an hour are served from cache (protects the public demo from Steam rate limits)."""
    return S.fetch_reviews(appid, max_reviews=max_n, review_type=rtype, language=lang, filter_name=fname,
                           date_start=ds_, date_end=de_, api_key=key)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_game_name(appid: str):
    return S.fetch_game_name(appid)


settings = get_settings()
try:
    store = get_store()
except StorageError as exc:   # e.g. read-only or corrupted database file
    st.error(f"The local database could not be opened: {exc}")
    st.stop()
models_available = M.list_models()
model_labels = {m["model_id"]: f"{m['name']} · {m['model_id'][-14:]}"
                + (" · SYNTHETIC" if m["dataset"].get("kind") == "synthetic_fixture" else "")
                + (" · demo bundle" if m.get("_origin") == "demo" else "")
                for m in models_available}


def goto(page_name: str) -> None:
    st.session_state["nav"] = page_name


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Media Sentiment Analytics")
    page = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.subheader("Active inference model")
    if models_available:
        active_id = st.selectbox("Model used for new analyses", list(model_labels), format_func=model_labels.get,
                                 help="Used on 'Single review' and as the default on 'Datasets & runs'. "
                                      "Independent from the model inspected on 'Benchmarking'.")
        active_meta = next(m for m in models_available if m["model_id"] == active_id)
        if active_meta["dataset"].get("kind") == "synthetic_fixture":
            st.warning("Trained on a synthetic development fixture - NOT valid for research results.")
        use_custom_thr = st.checkbox("Override abstention threshold", value=False,
                                     help="Predictions with confidence below the threshold are shown as 'Uncertain'.")
        thr_override = st.slider("Threshold", 0.50, 0.99, float(active_meta.get("abstain_threshold", 0.5)), 0.01) if use_custom_thr else None
    else:
        active_id, active_meta, thr_override = None, None, None
        st.info("No trained model yet. Go to **Benchmarking** to train on a labelled dataset.")
    st.divider()
    _sc = scorer_status()
    st.caption(f"Aspect sentiment engine: **{_sc['name']}**")
    if settings.is_cloud:
        st.warning("Public demo: data you import or analyse here is stored temporarily and may disappear when the app "
                   "restarts. Download anything you want to keep (CSV / JSON / PDF).")
    else:
        st.caption(f"Data directory: `{settings.data_dir}`")


def need_model() -> bool:
    if not active_id:
        st.info("No model available. Train one on **Benchmarking** (real labelled data) or create the development demo model there.")
        return False
    return True


def run_picker(key: str, labeled_only: bool = False):
    runs = store.list_runs()
    if runs.empty:
        st.info("No analysis runs yet. Import a dataset on **Data import**, then run an analysis on **Datasets & runs**.")
        return None, None
    runs = runs.assign(label=runs["product_name"].fillna(runs["dataset_name"]).astype(str) + " · " + runs["dataset_name"]
                       + " · " + runs["model_name"] + " · " + runs["created_at"].str[:16])
    rid = st.selectbox("Analysis run", runs["run_id"], format_func=lambda r: runs.set_index("run_id").loc[r, "label"], key=key,
                       help="Every statistic on this page refers to exactly this dataset + model combination.")
    return rid, {**runs.set_index("run_id").loc[rid].to_dict(), "run_id": rid}


def bar(df: pd.DataFrame, x: str, y: str | list[str], horizontal: bool = False):
    st.bar_chart(df.set_index(x)[y], horizontal=horizontal)


# ============================================================================= OVERVIEW
def page_overview():
    st.header("Overview")
    rid, run = run_picker("ov_run")
    if not rid:
        return
    frame = store.get_run_frame(rid)
    meta = next((m for m in models_available if m["model_id"] == run["model_id"]), None)
    classes = meta["classes"] if meta else sorted(set(frame["predicted"]) - {M.UNCERTAIN, M.UNSUPPORTED})
    ece = meta["metrics"].get("ece") if meta else None
    if meta and meta["dataset"].get("kind") == "synthetic_fixture":
        st.warning("This run used a model trained on synthetic development data. Treat all outputs as a software demo only.")
    with st.expander("Filters (apply to this run only)", expanded=False):
        c1, c2 = st.columns(2)
        sent = c1.multiselect("Predicted label", sorted(frame["predicted"].unique()), default=[])
        has_ts = frame["published_at"].notna().any()
        dr = None
        if has_ts:
            lo, hi = frame["published_at"].min().date(), frame["published_at"].max().date()
            dr = c2.date_input("Review date range", (lo, hi), min_value=lo, max_value=hi)
            dr = dr if isinstance(dr, tuple) and len(dr) == 2 else None
        else:
            c2.caption("No review timestamps in this dataset: date filtering and temporal analytics are disabled.")
    f = filter_run_frame(frame, sentiments=sent or None, date_range=dr)
    if f.empty:
        st.warning("No reviews match the filters.")
        return
    k = A.compute_kpis(f, classes, ece)
    cols = st.columns(5)
    cols[0].metric("Reviews", f"{k['n_reviews']:,}", help="After filters; Unsupported inputs included in this count.")
    cols[1].metric("Positive (of classified)", f"{k['positive_share']:.1%}" if "positive_share" in k and k["n_classified"] else "n/a",
                   help="n_positive / n_classified. Classified = not Uncertain and not Unsupported. Not a CSAT score.")
    cols[2].metric("Negative (of classified)", f"{k['negative_share']:.1%}" if "negative_share" in k and k["n_classified"] else "n/a",
                   help="n_negative / n_classified.")
    cols[3].metric("Uncertain (of all)", f"{k['uncertain_share']:.1%}", help="n_uncertain / n_reviews: confidence below the model's abstention threshold.")
    cols[4].metric("Unsupported", f"{k['n_unsupported']:,}", help="Empty, symbol-only, too short or out-of-vocabulary input.")
    if k["n_reviews"] and "positive_share_of_all" in k:
        st.caption(f"Of ALL {k['n_reviews']:,} reviews: Positive {k['positive_share_of_all']:.1%} · Negative "
                   f"{k.get('negative_share_of_all', float('nan')):.1%} · Uncertain {k['uncertain_share']:.1%} · Unsupported "
                   f"{k['unsupported_share']:.1%} (sums to 100%).")
    if k.get("supplied_labels"):
        sl = k["supplied_labels"]
        st.caption(f"Supplied labels (e.g. Steam 'Recommended'): {sl['positive_share']:.1%} positive of {sl['n']:,} labelled reviews "
                   f"(95% CI {sl['positive_ci95'][0]:.1%}-{sl['positive_ci95'][1]:.1%}). This is the authors' recommendation, "
                   "shown separately from the text classifier.")
    if k["has_neutral_class"]:
        st.metric("Neutral share", f"{k['neutral_share']:.1%}")
    else:
        st.caption("This model is binary (Positive/Negative): it has no Neutral class. 'Uncertain' means low confidence, not neutral sentiment.")
    if k["confidence_interpretable"]:
        st.caption(f"Mean confidence {k['mean_confidence']:.1%} (calibration error ECE={ece:.3f} on the model's test split).")
    else:
        st.caption("Mean model probability is shown only for calibrated models (ECE ≤ 0.10); it is not reported as 'confidence' here.")
    if k["label_agreement"]:
        la = k["label_agreement"]
        st.info(f"Agreement with supplied labels: **{la['accuracy']:.1%}** on {la['n']} reviews "
                f"(95% CI {la['ci95'][0]:.1%}-{la['ci95'][1]:.1%}). Supplied labels (e.g. Steam recommend flag) are proxies for text sentiment.")

    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment distribution")
        dist = f["predicted"].value_counts().rename_axis("label").reset_index(name="reviews")
        bar(dist, "label", "reviews")
    with right:
        st.subheader("Trend (real review dates)")
        freq = st.radio("Period", ["D", "W", "M"], index=1, horizontal=True, format_func={"D": "Daily", "W": "Weekly", "M": "Monthly"}.get)
        t = A.trends(f, freq)
        if t is None:
            st.info("Temporal analytics disabled: no (or too few distinct) review timestamps.")
        else:
            st.line_chart(t.set_index("period")[["negative_share", "positive_share"]])
            st.bar_chart(t.set_index("period")["n"])
            st.caption("Periods with fewer than 5 classified reviews are noisy.")

    asp = store.get_aspects(rid)
    asp = asp[asp["review_id"].isin(f["review_id"])]
    stats = A.aspect_stats(asp, len(f))
    st.subheader("Preliminary assessment")
    with st.expander("Assessment thresholds (heuristic, configurable)"):
        c = st.columns(4)
        cfg = A.RiskConfig(min_reviews=c[0].number_input("Min. reviews", 10, 100000, 100),
                           elevated_negative=c[1].slider("Elevated >", 0.05, 0.9, 0.30, 0.01),
                           watch_negative=c[2].slider("Watch >", 0.01, 0.9, 0.15, 0.01),
                           min_aspect_mentions=c[3].number_input("Min. aspect mentions", 5, 1000, 30))
    ass = A.assess(k, A.aspect_stats(asp, len(f), cfg.min_aspect_mentions), cfg)
    {"insufficient_evidence": st.warning, "elevated": st.error, "watch": st.warning, "no_elevated_indicator": st.success}[ass.level](f"**{ass.headline}**")
    for b in ass.basis:
        st.write("• " + b)
    st.write("**Evidence-linked suggestions**")
    for i, r in enumerate(ass.recommendations, 1):
        st.write(f"{i}. {r}")
    for w in ass.warnings:
        st.caption("⚠ " + w)

    st.subheader("Review explorer")
    q1, q2, q3 = st.columns([3, 1, 1])
    query = q1.text_input("Search text (literal match)")
    use_rx = q2.checkbox("Regex", help="Advanced: treat the query as a regular expression.")
    page_size = q3.selectbox("Rows", [10, 25, 50, 100], index=1)
    try:
        sf = search_text(f, query, regex=use_rx)
    except FilterError as exc:
        st.error(str(exc))
        sf = f
    sort_by = st.selectbox("Sort by", ["published_at", "confidence", "votes_helpful", "playtime_hours"])
    sf = sf.sort_values(sort_by, ascending=False, na_position="last")
    pg = st.number_input("Page", 1, paginate(sf, 1, page_size)[1], 1)
    view, pages = paginate(sf, int(pg), page_size)
    st.caption(f"{len(sf):,} reviews match · page {int(pg)} of {pages}")
    st.dataframe(view[["review_id", "text", "original_label", "predicted", "confidence", "published_at", "playtime_hours"]])


# ============================================================================= SINGLE REVIEW
def page_single():
    st.header("Single review")
    if not need_model():
        return
    pred = get_predictor(active_id, thr_override)
    profile_name = st.selectbox("Aspect profile", list(PROFILES), help="Game categories are not applied to movie reviews: pick the matching profile.")
    if "single_text" not in st.session_state:
        st.session_state["single_text"] = ""
    cols = st.columns(len(SAMPLES))
    for col, (lab, txt) in zip(cols, SAMPLES.items()):
        col.button(lab, key=f"smp_{lab}", on_click=lambda t=txt: st.session_state.update(single_text=t))
    text = st.text_area("Review text", key="single_text", height=140)
    if not st.button("Analyse", type="primary"):
        return
    if not text.strip():
        st.warning("Please enter some review text.")
        return
    res = pred.predict([text]).iloc[0]
    if res["label"] == M.UNSUPPORTED:
        st.error(f"No prediction made: {res['status_message']}")
    else:
        lab = res["label"]
        {"Positive": st.success, "Negative": st.error, M.UNCERTAIN: st.warning}.get(lab, st.info)(
            f"**{lab}**" + (f" - confidence {res['confidence']:.1%}" if lab != M.UNCERTAIN else
                            f" - top class probability {res['confidence']:.1%} is below the {pred.meta.get('abstain_threshold'):.2f} threshold"))
        probs = {c: res[f"p_{c.lower()}"] for c in pred.classes}
        st.bar_chart(pd.Series(probs, name="probability"))
        ece = pred.meta["metrics"].get("ece")
        st.caption(f"Probabilities are model outputs; calibration error on the test split: ECE={ece:.3f}." if ece is not None else "Calibration not evaluated.")
        if len(text) > get_settings().max_text_chars:
            st.caption("Text was truncated for classification.")
        if not pred.meta["has_neutral_class"]:
            st.caption("Binary model: it cannot output genuine Neutral sentiment.")
        ex = explain_local(pred.pipe, text)
        st.subheader("Why? (local explanation)")
        st.caption(f"Method: {ex['method']} · scope: {ex['scope']}")
        e1, e2 = st.columns(2)
        e1.write("**Supports the predicted class**")
        e1.dataframe(pd.DataFrame(ex["supporting"], columns=["feature", "contribution"]))
        e2.write("**Pushes against it**")
        e2.dataframe(pd.DataFrame(ex["opposing"], columns=["feature", "contribution"]))
        for n in ex["notes"]:
            st.caption(n)
    st.subheader("Aspects (keyword baseline)")
    scorer = get_scorer()
    ar = analyse_aspects(text, PROFILES[profile_name], scorer).by_aspect()
    if not ar:
        st.info("No configured aspect is mentioned in this text.")
    else:
        st.dataframe(pd.DataFrame([{"aspect": a, "sentiment": v["label"] + (" (mixed)" if v["mixed"] else ""),
                                    "score": round(v["compound"], 2), "mentions": v["n_mentions"],
                                    "matched keyword(s)": v["matched"], "evidence": " | ".join(v["snippets"])}
                                   for a, v in ar.items()]))
    st.caption(f"Scorer: {scorer.name}. Transparent heuristic, not a trained ABSA model. Single reviews are not saved to datasets.")


# ============================================================================= DATA IMPORT
def page_import():
    st.header("Data import")
    tab_csv, tab_steam = st.tabs(["CSV / JSON file", "Steam API"])
    with tab_csv:
        st.write("Upload a CSV/TSV/JSON/JSONL export (e.g. a legally obtained Steam reviews dataset). Parsing starts when you press **Validate**; nothing is saved until you press **Save dataset**.")
        up = st.file_uploader("File", type=["csv", "tsv", "txt", "json", "jsonl"])
        if up is not None:
            raw = up.getvalue()
            fid = hashlib.sha256(raw).hexdigest()[:12]
            if st.button("Parse file"):
                try:
                    st.session_state["imp"] = {"fid": fid, "name": up.name, "raw_df": D.read_table(raw, up.name)}
                except D.DatasetError as exc:
                    st.session_state.pop("imp", None)
                    st.error(str(exc))
            imp = st.session_state.get("imp")
            if imp and imp["fid"] == fid:
                raw_df = imp["raw_df"]
                st.write(f"Parsed **{len(raw_df):,}** rows, columns: {list(raw_df.columns)}")
                st.dataframe(raw_df.head(10))
                sug = D.suggest_mapping(raw_df)
                none = ["(none)"]
                mp = {}
                cc = st.columns(4)
                for i, (fld, lab) in enumerate([("text", "Review text *"), ("label", "Label"), ("published_at", "Date / timestamp"), ("review_id", "Review id"),
                                                ("playtime_hours", "Playtime"), ("votes_helpful", "Helpful votes")]):
                    opts = none + list(raw_df.columns)
                    idx = opts.index(sug[fld]) if sug.get(fld) in opts else 0
                    v = cc[i % 4].selectbox(lab, opts, index=idx, key=f"map_{fld}_{fid}")
                    mp[fld] = None if v == "(none)" else v
                drop = st.checkbox("Drop duplicate reviews", True)
                if st.button("Validate"):
                    try:
                        st.session_state["prepared"] = {"fid": fid, "p": D.prepare_dataset(raw_df, mp, drop_duplicates=drop), "name": imp["name"]}
                    except D.DatasetError as exc:
                        st.session_state.pop("prepared", None)
                        st.error(str(exc))
            prep = st.session_state.get("prepared")
            if prep and prep["fid"] == fid:
                s = prep["p"].summary
                m = st.columns(5)
                m[0].metric("Rows kept", f"{s['rows_kept']:,}")
                m[1].metric("Missing text", s["missing_reviews"])
                m[2].metric("Duplicates", s["duplicate_reviews"])
                m[3].metric("Unprocessable", s["unprocessable_rows"])
                m[4].metric("Avg. length", f"{s['avg_text_chars']:.0f}")
                st.write("Labels:", s["label_distribution"] or "none supplied", "· Language guess (heuristic):", s["language_guess_distribution"],
                         "· Timestamps:", "yes" if s["has_timestamps"] else "no")
                for w in prep["p"].warnings:
                    st.warning(w)
                n1, n2, n3 = st.columns(3)
                name = n1.text_input("Dataset name", prep["name"])
                pname = n2.text_input("Product name", "")
                cat = n3.selectbox("Media category", list(PROFILES.keys()) + ["Other"])
                if st.button("Save dataset", type="primary"):
                    dsid, created = store.add_dataset(prep["p"].df, name=name or prep["name"], source="file_import", summary=s,
                                                      product_name=pname or None, media_category=cat,
                                                      provenance={"filename": prep["name"], "file_sha256_prefix": fid})
                    (st.success if created else st.info)(f"Dataset saved as **{dsid}**." if created else
                                                         f"An identical dataset already exists (**{dsid}**); nothing was duplicated.")
    with tab_steam:
        st.write("Fetches reviews through Valve's official **IUserReviewsService/GetAppReviews/v1** API (checked live on 2026-11-12; "
                 "the old `/appreviews` URL now redirects to the store page). No key is needed. If Steam is unavailable, use the CSV/JSON import.")
        c = st.columns(4)
        app_id = c[0].text_input("Steam link or App ID", "730", help="Paste a store link such as https://store.steampowered.com/app/1145360/Hades/ or an App ID (730 = Counter-Strike 2)")
        max_n = c[1].number_input("Max reviews", 20, settings.max_steam_reviews, min(300, settings.max_steam_reviews), 20,
                                  help=f"Upper bound for one fetch ({settings.max_steam_reviews} in this deployment).")
        rtype = c[2].selectbox("Recommendation", ["all", "positive", "negative"])
        lang = c[3].text_input("Language", "english", help="Steam API language code, or 'all'")
        c2 = st.columns(3)
        fname = c2[0].selectbox("Order", ["recent", "updated", "helpful"])
        use_dates = c2[1].checkbox("Limit to date range")
        dr = c2[2].date_input("Range", (pd.Timestamp.now() - pd.Timedelta(days=30), pd.Timestamp.now())) if use_dates else None
        key = steam_key()
        st.caption("API key: " + ("found in environment/secrets" if key else "none (anonymous, lower rate limit)"))
        if st.button("Fetch reviews", type="primary"):
            bar_ = st.progress(0.0, "Contacting Steam...")
            try:
                ds_, de_ = (None, None)
                if use_dates and isinstance(dr, tuple) and len(dr) == 2:
                    ds_, de_ = int(pd.Timestamp(dr[0], tz="UTC").timestamp()), int((pd.Timestamp(dr[1], tz="UTC") + pd.Timedelta(days=1)).timestamp())
                appid = S.validate_app_id(app_id)
                res = cached_steam_fetch(str(appid), int(max_n), rtype, lang, fname, ds_, de_, key)
                name = cached_game_name(str(appid)) or f"App {appid}"
                st.session_state["steam_fetch"] = {"res": res, "app_id": str(appid), "name": name, "lang": lang, "type": rtype}
                bar_.empty()
            except S.SteamError as exc:
                bar_.empty()
                st.session_state.pop("steam_fetch", None)
                st.error(f"{exc}")
                st.info("Fallback: export reviews from a source you are allowed to use and import them on the CSV / JSON tab.")
        sf = st.session_state.get("steam_fetch")
        if sf:
            res = sf["res"]
            st.markdown(f"**{sf['name']}** (App {sf['app_id']}) · fetched, not saved yet · {len(res.df)} reviews, {res.pages} page(s), "
                        f"stopped: {res.stopped_reason}, total matching on Steam: {res.total_matching}")
            if res.query_summary:
                q = res.query_summary
                st.caption(f"Steam's own summary for this language: {q.get('review_score_desc', '?')} · {q.get('total_positive', '?'):,} positive / "
                           f"{q.get('total_negative', '?'):,} negative reviews in total. The fetched sample is the most recent "
                           f"{len(res.df)} and need not have the same proportions.")
            if len(res.df):
                lens = res.df["text"].str.split().str.len()
                st.caption(f"Words per review: median {lens.median():.0f}, 90th percentile {lens.quantile(0.9):.0f}; "
                           f"empty texts: {int((res.df['text'].str.strip() == '').sum())}.")
            st.caption("The 'Positive/Negative' label is Steam's recommend flag - a proxy for sentiment, not a text-sentiment annotation.")
            st.dataframe(res.df.head(20))
            if not res.df.empty and st.button("Save to datasets"):
                prep = D.prepare_dataset(S.pseudonymise_ids(res.df, sf["app_id"]), {"text": "text", "label": "label", "published_at": "published_at", "review_id": "review_id",
                                                                                   "playtime_hours": "playtime_hours", "votes_helpful": "votes_helpful"}, drop_duplicates=False)
                existing = store.list_datasets()
                match = existing[(existing["source"] == "steam_api") & (existing["product_id"] == sf["app_id"])]
                if len(match):
                    dsid = match.iloc[0]["dataset_id"]
                    added = store.append_reviews(dsid, prep.df)
                    st.success(f"Appended {added} new reviews to **{dsid}** ({len(prep.df) - added} already present were skipped). Re-run analysis to include them.")
                else:
                    dsid, _ = store.add_dataset(prep.df, name=f"{sf['name']} (Steam)", source="steam_api", summary=prep.summary, product_id=sf["app_id"],
                                                product_name=sf["name"], provenance={"endpoint": S.ENDPOINT, "language": sf["lang"], "review_type": sf["type"],
                                                                                     "params": res.params, "query_summary": res.query_summary,
                                                                                     "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                                                                     "ids": "pseudonymised", "label": "Steam voted_up (recommendation)"})
                    st.success(f"Saved as **{dsid}**.")


# ============================================================================= DATASETS & RUNS
def page_datasets():
    st.header("Datasets & analysis runs")
    ds = store.list_datasets()
    if ds.empty:
        st.info("No datasets yet. Use **Data import**.")
        return
    st.dataframe(ds)
    dsid = st.selectbox("Dataset", ds["dataset_id"], format_func=lambda d: f"{ds.set_index('dataset_id').loc[d, 'name']} ({d})")
    info = store.get_dataset(dsid)
    s = info["summary"]
    st.caption(f"Source: {info['source']} · rows {ds.set_index('dataset_id').loc[dsid, 'n_reviews']} · labels {s.get('label_distribution')} · fingerprint {info['fingerprint']}")
    st.subheader("Run analysis")
    if need_model():
        c = st.columns(3)
        mid = c[0].selectbox("Model", list(model_labels), index=list(model_labels).index(active_id), format_func=model_labels.get, key="run_model")
        prof_name = c[1].selectbox("Aspect profile", ["(none)"] + list(PROFILES), index=1 if info["media_category"] in ("Video games", None) else 2)
        force = c[2].checkbox("Re-run even if identical run exists")
        custom_profile, label_for_run = None, (None if prof_name == "(none)" else prof_name)
        if prof_name != "(none)":
            base = PROFILES[prof_name]
            with st.expander("Aspect categories (enable / disable / merge)"):
                enabled = st.multiselect("Enabled categories", list(base), default=list(base))
                merge_sel = st.multiselect("Merge selected categories into one (optional)", enabled)
                merge_name = st.text_input("Merged category name", "Technical (merged)")
            merge = {merge_name: merge_sel} if len(merge_sel) > 1 and merge_name.strip() else None
            if len(enabled) != len(base) or merge:
                custom_profile = make_profile(base, enabled, merge)
                tag = hashlib.sha1(json.dumps(sorted(custom_profile)).encode()).hexdigest()[:6]
                label_for_run = f"{prof_name} (custom {tag})"
        if st.button("Run analysis", type="primary"):
            pbar = st.progress(0.0, "Starting")
            try:
                rid, created = run_analysis(store, dsid, get_predictor(mid, thr_override), profile_name=label_for_run,
                                            profile=custom_profile, force=force, progress=lambda f, m: pbar.progress(min(f, 1.0), m))
                pbar.empty()
                (st.success if created else st.info)(f"Run **{rid}** created." if created else f"An identical run already exists (**{rid}**); nothing was duplicated.")
            except (StorageError, ValueError) as exc:
                pbar.empty()
                st.error(str(exc))
    st.subheader("Runs on this dataset")
    runs = store.list_runs(dsid)
    st.dataframe(runs[["run_id", "model_name", "model_version", "created_at", "threshold", "aspect_profile", "scorer", "n_reviews"]] if len(runs) else runs)
    if len(runs) > 1:
        st.caption("Model agreement across runs on this dataset")
        frames = {r: store.get_run_frame(r).set_index("review_id")["predicted"] for r in runs["run_id"]}
        agree = pd.DataFrame({a: {b: float((frames[a] == frames[b]).mean()) for b in frames} for a in frames})
        st.dataframe(agree.style.format("{:.1%}") if hasattr(agree, "style") else agree)
    d1, d2 = st.columns(2)
    with d1:
        if len(runs):
            rdel = st.selectbox("Run to delete", runs["run_id"])
            if st.button("Delete run"):
                store.delete_run(rdel)
                st.success("Run deleted (source reviews kept).")
                st.rerun()
    with d2:
        ok = st.checkbox("I understand this deletes the dataset and all its runs")
        if st.button("Delete dataset", disabled=not ok):
            store.delete_dataset(dsid)
            st.success("Dataset deleted.")
            st.rerun()
    st.subheader("Maintenance")
    m1, m2 = st.columns(2)
    if m1.button("Create database backup"):
        st.success(f"Backup written to {store.backup()}")
    days = m2.number_input("Delete runs older than (days)", 1, 3650, 365)
    if m2.button("Purge old runs"):
        st.success(f"Removed {store.purge_runs_older_than(int(days))} runs.")


# ============================================================================= ASPECT ANALYTICS
def page_aspects():
    st.header("Aspect analytics")
    st.caption("Dictionary + lexicon baseline. Statistics are per REVIEW: 'mentions' = reviews mentioning the aspect; "
               "'% negative' = reviews whose verdict on the aspect is negative / reviews mentioning it; 'coverage' = mentions / all reviews in the run. "
               "Unmentioned aspects are not counted as neutral. Aspects with few mentions are flagged unreliable.")
    rid, run = run_picker("asp_run")
    if not rid:
        return
    if run["aspect_profile"] == "none":
        st.info("This run was made without an aspect profile. Re-run the analysis with a profile on **Datasets & runs**.")
        return
    frame, asp = store.get_run_frame(rid), store.get_aspects(rid)
    min_n = st.slider("Minimum mentions to treat an aspect as reliable", 5, 200, 30)
    stats = A.aspect_stats(asp, len(frame), min_n)
    if stats.empty:
        st.info("No aspect mentions found in this run.")
        return
    st.write(f"Coverage: **{asp['review_id'].nunique():,}** of {len(frame):,} reviews mention at least one aspect.")
    show = stats.assign(coverage=(stats["coverage"] * 100).round(1), positive_share=(stats["positive_share"] * 100).round(0),
                        negative_share=(stats["negative_share"] * 100).round(0), mean_compound=stats["mean_compound"].round(2))
    show = show.assign(mixed_share=(stats["mixed_share"] * 100).round(0), ci=[f"{lo:.0%}-{hi:.0%}" for lo, hi in zip(stats["negative_ci_low"], stats["negative_ci_high"])])
    st.dataframe(show[["aspect", "mentions", "segment_mentions", "coverage", "positive_share", "negative_share", "ci", "mixed_share", "mean_compound", "reliable"]]
                 .rename(columns={"mentions": "reviews mentioning", "segment_mentions": "segments", "coverage": "coverage %",
                                  "positive_share": "% positive", "negative_share": "% negative", "ci": "% negative 95% CI",
                                  "mixed_share": "% mixed"}))
    st.bar_chart(stats.set_index("aspect")[["positive_share", "negative_share"]], horizontal=True, color=["#2a7f62", "#b5483a"])
    a1, a2 = st.columns(2)
    crit, praised = A.top_aspects(stats, "criticized"), A.top_aspects(stats, "praised")
    a1.write("**Most criticized (reliable aspects only)**")
    a1.dataframe(crit[["aspect", "negative_share", "mentions"]])
    a2.write("**Most praised (reliable aspects only)**")
    a2.dataframe(praised[["aspect", "positive_share", "mentions"]])
    pick = st.selectbox("Inspect aspect", stats["aspect"])
    n_pick = int(stats.set_index("aspect").loc[pick, "mentions"])
    if n_pick < min_n:
        st.warning(f"Only {n_pick} mentions - not enough to call this a trend.")
    e1, e2 = st.columns(2)
    for col, lab in ((e1, "Positive"), (e2, "Negative")):
        col.write(f"**Representative {lab.lower()} excerpts**")
        for ex in A.representative_excerpts(asp, frame, pick, lab):
            col.write(f"> {ex}")
    if "matched" in asp.columns:
        with st.expander("Evidence: which keyword triggered the aspect, and in which text segment"):
            ev = asp[asp["aspect"] == pick][["review_id", "label", "compound", "matched", "snippet"]].head(50)
            st.dataframe(ev.rename(columns={"matched": "keyword", "snippet": "scored segment"}))
            kwc = asp[asp["aspect"] == pick]["matched"].dropna().str.split(", ").explode().value_counts().head(15)
            if len(kwc):
                st.caption("Most frequent trigger keywords: " + ", ".join(f"{k} ({v})" for k, v in kwc.items()))
    freq = st.radio("Aspect trend period", ["W", "M"], horizontal=True, format_func={"W": "Weekly", "M": "Monthly"}.get)
    at = A.aspect_trends(frame, asp, pick, freq)
    if at is None:
        st.info("Aspect trend unavailable (needs review timestamps spanning at least two periods).")
    else:
        st.line_chart(at.set_index("period")["mean_compound"])
        st.caption("Mean lexicon score of mentions per period; check the mention counts before interpreting:")
        st.bar_chart(at.set_index("period")["mentions"])


# ============================================================================= BENCHMARKING
def fig_confusion(cm, classes, title):
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), [f"Pred {c}" for c in classes], rotation=20)
    ax.set_yticks(range(len(classes)), [f"True {c}" for c in classes])
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i][j], ha="center", va="center", color="black")
    ax.set_title(title, fontsize=9)
    return fig


def page_bench():
    st.header("Model benchmarking")
    st.caption("Train/validation/test split is stratified and seeded. Vectorizers and models are fitted on the training split only; "
               "the abstention threshold is chosen on validation; the test split is used once for the reported metrics.")
    ds = store.list_datasets()
    labeled = []
    for _, r in ds.iterrows():
        sm = store.get_dataset(r["dataset_id"])["summary"]
        if sm.get("labeled_rows", 0) >= 60 and len(sm.get("label_distribution", {})) >= 2:
            labeled.append(r["dataset_id"])
    if not labeled:
        st.info("No suitable labelled dataset (needs ≥ 2 classes and ≥ 60 labelled rows). Import one on **Data import**.")
    else:
        c = st.columns(4)
        dsid = c[0].selectbox("Labelled dataset", labeled, format_func=lambda d: f"{ds.set_index('dataset_id').loc[d, 'name']} ({d})")
        seed = c[1].number_input("Seed", 0, 10_000, get_settings().random_state)
        test_size = c[2].slider("Test share", 0.1, 0.4, 0.15, 0.05)
        cv = c[3].selectbox("CV folds (train split)", [0, 3, 5], index=1)
        kinds = st.multiselect("Models", list(M.MODEL_KINDS), default=list(M.MODEL_KINDS), format_func=M.MODEL_KINDS.get)
        info = store.get_dataset(dsid)
        if info["source"] == "steam_api" or "recommend" in json.dumps(info["provenance"]).lower():
            st.warning("Steam labels are the author's recommend / not-recommend vote, a PROXY for text sentiment (sarcasm, mixed reviews and "
                       "playtime-driven votes make it noisy). Reported metrics measure agreement with this proxy.")
        if st.button("Run benchmark", type="primary") and kinds:
            rev = store.get_reviews(dsid)
            try:
                tr, va, te, rep = D.make_splits(rev, val_size=0.15, test_size=test_size, seed=int(seed))
            except D.DatasetError as exc:
                st.error(str(exc))
                tr = None
            if tr is not None:
                dinfo = {"kind": "real", "dataset_id": dsid, "name": info["name"], "source": info["source"], "fingerprint": info["fingerprint"], "split": rep}
                prog, results = st.progress(0.0), []
                for i, k in enumerate(kinds):
                    results.append(M.train_and_evaluate(k, tr, va, te, dataset_info=dinfo, cv_folds=int(cv), seed=int(seed)))
                    prog.progress((i + 1) / len(kinds), f"Trained {M.MODEL_KINDS[k]}")
                prog.empty()
                eid = store.save_experiment(f"{info['name']} seed={seed}", {"dataset": dinfo, "kinds": kinds, "seed": int(seed), "test_size": test_size},
                                            {m["model_id"]: m["metrics"] for m in results})
                st.session_state["bench"] = {"results": results, "split": rep, "eid": eid}
                st.success(f"Experiment {eid} saved; models persisted. Refresh the sidebar model list by interacting with any control.")
    b = st.session_state.get("bench")
    if b:
        st.subheader("Latest experiment")
        rep = b["split"]
        st.write(f"Split: train {rep['n_train']}, validation {rep['n_val']}, test {rep['n_test']} · near-duplicates test↔train: "
                 f"{rep.get('near_duplicates_test_vs_train', 'n/a')} (cosine ≥ {rep.get('near_dup_threshold')}) · seed {rep['seed']}")
        rows = []
        for m in b["results"]:
            x = m["metrics"]
            rows.append({"Model": m["name"], "Accuracy": x["accuracy"], "Acc. 95% CI": f"{x['accuracy_ci95'][0]:.3f}-{x['accuracy_ci95'][1]:.3f}",
                         "Macro-F1": x["macro_f1"], "Weighted-F1": x["weighted_f1"], "Balanced acc.": x["balanced_accuracy"], "ROC-AUC": x.get("roc_auc"),
                         "ECE": x.get("ece"), "Brier": x.get("brier"), "CV macro-F1": (m["cross_validation"] or {}).get("macro_f1_mean"),
                         "Train s": x["train_seconds"], "ms/1000 docs": x["inference_ms_per_1000"], "Size KB": round(x["model_size_bytes"] / 1024)})
        tbl = pd.DataFrame(rows).set_index("Model")
        st.dataframe(tbl.round(4))
        st.download_button("Download results (CSV)", tbl.to_csv().encode("utf-8"), "benchmark_results.csv", "text/csv")
        st.download_button("Download full results (JSON)", json.dumps({"split": rep, "models": b["results"]}, indent=2, default=str).encode("utf-8"),
                           "benchmark_results.json", "application/json")
        insp = st.selectbox("Inspect model (independent of the active model)", [m["model_id"] for m in b["results"]],
                            format_func=lambda i: next(m["name"] for m in b["results"] if m["model_id"] == i))
        mm = next(m for m in b["results"] if m["model_id"] == insp)["metrics"]
        i1, i2 = st.columns(2)
        fig = fig_confusion(mm["confusion_matrix"], mm["classes"], "Confusion matrix (test split)")
        i1.pyplot(fig)
        plt.close(fig)
        i2.dataframe(pd.DataFrame(mm["classification_report"]).T.round(3))
        i2.caption(f"Abstention: threshold {mm['abstention']['threshold']}, coverage {mm['abstention']['coverage']:.1%}, accuracy on covered "
                   f"{mm['abstention']['accuracy_on_covered']}")
    with st.expander("Saved models and experiments"):
        for m in M.list_models():
            st.write(f"{m['model_id']} · {m['name']} · {m['dataset'].get('name')} ({m['dataset'].get('kind')}) · acc {m['metrics']['accuracy']:.3f}")
        st.write(f"{len(store.list_experiments())} experiments stored.")
    st.divider()
    st.subheader("Development demo model (synthetic data)")
    st.warning("For trying out the software only. The synthetic corpus is templated and trivially separable: its metrics say nothing about real-world accuracy.")
    if st.button("Train development demo model"):
        df = synthetic_reviews(200)
        tr, va, te, rep = D.make_splits(df)
        meta = M.train_and_evaluate("logreg", tr, va, te, dataset_info={"kind": "synthetic_fixture", "name": "synthetic development fixture", "split": rep}, cv_folds=0)
        st.success(f"Created {meta['model_id']} (synthetic). Select it in the sidebar.")


# ============================================================================= REPORTS
def page_reports():
    st.header("Reports & export")
    rid, run = run_picker("rep_run")
    if not rid:
        return
    frame, asp = store.get_run_frame(rid), store.get_aspects(rid)
    meta = next((m for m in models_available if m["model_id"] == run["model_id"]), None)
    if meta is None:
        st.error("The model used for this run is no longer available; metadata for the report is incomplete.")
        return
    sent = st.multiselect("Include predicted labels", sorted(frame["predicted"].unique()), default=[])
    f = filter_run_frame(frame, sentiments=sent or None)
    if f.empty:
        st.warning("No reviews match.")
        return
    classes = meta["classes"]
    k = A.compute_kpis(f, classes, meta["metrics"].get("ece"))
    a = asp[asp["review_id"].isin(f["review_id"])]
    stats = A.aspect_stats(a, len(f))
    ass = A.assess(k, stats)
    ds = store.get_dataset(run["dataset_id"])
    filters = {"predicted_labels": sent or "all"}
    exc = {r.aspect: A.representative_excerpts(a, f, r.aspect, "Negative", 2) for r in A.top_aspects(stats, "criticized", 3).itertuples()}
    if st.button("Build PDF report", type="primary"):
        try:
            st.session_state["pdf"] = (rid, R.build_pdf(title="Media Sentiment Analytics Report", dataset=ds, run=run, model_meta=meta, filters=filters, kpis=k,
                                                         classes=classes, stats=stats, assessment=ass, excerpts=exc, trend_df=A.trends(f, "W")))
        except (OSError, ValueError, RuntimeError) as exc_:
            st.error(f"Report generation failed: {exc_}")
    pdf = st.session_state.get("pdf")
    if pdf and pdf[0] == rid:
        st.download_button("Download PDF", pdf[1], f"report_{rid}.pdf", "application/pdf")
    st.download_button("Download results (CSV)", R.export_csv(f, run, meta), f"results_{rid}.csv", "text/csv")
    st.download_button("Download summary (JSON)", R.export_json(dataset=ds, run=run, model_meta=meta, kpis=k, stats=stats, assessment=ass, filters=filters),
                       f"summary_{rid}.json", "application/json")


# ============================================================================= METHODOLOGY
def page_method():
    st.header("Methodology & status")
    st.markdown("""
**Status of components** (✔ implemented and tested · ◐ implemented, limited validation · ○ future work)

| Component | Status | How it was checked |
|---|---|---|
| Steam import (link or App ID, GetAppReviews/v1, pagination, 429/5xx retries, cache) | ✔ | live API response checked 2026-11-12; mocked tests for errors |
| CSV / JSON import with validation, de-duplication, exclusion counts | ✔ | unit tests incl. broken files |
| TF-IDF + Logistic Regression / Naive Bayes / Random Forest / calibrated linear SVM | ✔ | E1 on real Steam reviews (see Experiments) |
| Random vs leave-one-game-out evaluation, fixed seeds, leakage checks | ✔ | E1; integrity report in results/manifest.json |
| Uncertain / Unsupported outputs, abstention threshold chosen on validation | ✔ | unit tests |
| Aspect detection, dictionary v2 (phrases, exclusions, keyword evidence) | ◐ | E2 on a public annotated benchmark (presence only) |
| Aspect sentiment (VADER + game-domain terms, clause splitting, negation via VADER) | ◐ | small manual sample only (Annotation page), single annotator |
| Game comparison with Wilson CIs, reliability threshold, chi-square tests | ✔ | E3 |
| Manual annotation tool + agreement metrics (RQ5) | ✔ tool / ◐ results | depends on the annotated sample |
| PDF / CSV / JSON export | ✔ | unit tests |
| Anomaly / review-bombing detection | ○ library function only, not validated |
| Transformers (BERT/RoBERTa), neural ABSA, LLMs, multilingual support | ○ future work |

**Formulas used by the program**
* Positive (of classified) = n_positive / n_classified, where classified = not Uncertain and not Unsupported.
* Positive (of all) = n_positive / n_reviews; Positive + Negative (of all) + Uncertain + Unsupported = 100 %.
* Aspect coverage = reviews mentioning the aspect / all reviews in the run.
* Aspect negative share = reviews whose verdict on the aspect is negative / reviews mentioning the aspect (one verdict per review: the
  mean lexicon score of its mentions). 95 % intervals: Wilson score interval. "Reliable" = at least N reviews mention the aspect (default 30).

**Labels.** Steam's `voted_up` is the author's *recommendation*, not an independent annotation of text sentiment; E1 measures how well the
text predicts the recommendation. Text-sentiment agreement is checked separately on a manually annotated sample.

**Languages.** English only; other languages are flagged by a heuristic and are not validated.
""")
    sc = scorer_status()
    st.write(f"Aspect sentiment engine in use: `{sc['name']}` — {sc['note']}")
    st.caption("Documentation in the project folder: README.md, docs/THESIS_MATERIALS.md, docs/PROJECT_STATUS.md, RESEARCH_METHODOLOGY.md, ARCHITECTURE.md.")


# ============================================================================= results bundle helpers
def results_file(name: str):
    p = settings.results_dir / name
    return p if p.exists() else None


@st.cache_data(show_spinner=False)
def read_result(name: str, mtime: float) -> pd.DataFrame:     # mtime in the key -> re-read after a new experiment run
    try:
        return pd.read_csv(settings.results_dir / name)
    except pd.errors.EmptyDataError:                          # e.g. no between-game test was possible
        return pd.DataFrame()


def result(name: str) -> pd.DataFrame | None:
    p = results_file(name)
    return read_result(name, p.stat().st_mtime) if p else None


def result_manifest() -> dict:
    p = results_file("manifest.json")
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p else {}
    except (OSError, json.JSONDecodeError):
        return {}


def show_png(name: str, caption: str | None = None) -> None:
    p = results_file(name)
    if p:
        st.image(str(p), caption=caption)


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


# ============================================================================= START (demo tour)
def page_start():
    st.header("Media Sentiment Analytics")
    st.write("A research prototype for analysing user reviews of video games: it predicts whether a review is positive or "
             "negative, finds which game **aspects** (story, performance, price, ...) are praised or criticised, compares games "
             "and reports how reliable each number is.")
    man = result_manifest()
    e1, e3 = result("e1_summary.csv"), result("e3_games_overview.csv")
    if man.get("corpus"):
        c = man["corpus"]
        cols = st.columns(4)
        cols[0].metric("Steam reviews analysed", f"{c.get('kept_rows', 0):,}", help=f"{c.get('raw_rows', 0):,} collected, see Experiments → Data")
        cols[1].metric("Games", len(c.get("games", [])))
        if e1 is not None and len(e1):
            best = e1[(e1["split"] == "logo") & (e1["model"] != "Majority baseline")].sort_values("macro_f1_mean", ascending=False)
            if len(best):
                cols[2].metric("Best macro-F1, unseen games", f"{best.iloc[0]['macro_f1_mean']:.3f}", help=best.iloc[0]["model"] +
                               " — leave-one-game-out evaluation (the model never saw the game it is tested on)")
        e2 = result("e2_summary.csv")
        if e2 is not None and len(e2):
            v2 = e2[e2["method"].str.startswith("Dictionary v2") & e2["evaluated_on"].str.startswith("test")]
            if len(v2):
                cols[3].metric("Aspect detection macro-F1", f"{v2.iloc[0]['macro_f1']:.3f}", help="Dictionary v2 on the public benchmark test split (E2)")
        st.caption(f"Data collected {str(c.get('collected_at', '?'))[:10]} via the official Steam API. Results computed {str(man.get('created_at', '?'))[:10]}.")
    else:
        st.info("No experiment results are bundled with this installation yet (run `python scripts/run_experiments.py`). "
                "You can still analyse your own data: start with **Data import**.")
    st.subheader("Suggested tour (5 minutes)")
    steps = [("1. Try one review", "Single review", "Type or pick a review: the classifier verdict, why it decided so, and per-aspect sentiment with the keyword evidence."),
             ("2. Compare games", "Game comparison", "Eight Steam games side by side: recommendation share, text-model share and the game × aspect heat map."),
             ("3. See the experiments", "Experiments", "E1 model comparison (random vs unseen-game evaluation), E2 aspect-detection benchmark, E3 statistical tests."),
             ("4. Analyse your own game", "Data import", "Paste a Steam link, fetch reviews, then run an analysis on Datasets & runs.")]
    for title, target, text in steps:
        c1, c2 = st.columns([1, 4])
        c1.button(title, key=f"tour_{target}", on_click=goto, args=(target,))
        c2.write(text)
    if e3 is not None and len(e3):
        st.subheader("Games in the research corpus")
        st.dataframe(e3[["game", "genre", "reviews", "recommended_share", "text_positive_share_of_classified", "most_mentioned_aspect",
                         "most_negative_reliable_aspect"]].rename(columns={"recommended_share": "Steam 'Recommended' share",
                                                                           "text_positive_share_of_classified": "Text model: positive (of classified)"})
                     .style.format({"Steam 'Recommended' share": "{:.0%}", "Text model: positive (of classified)": "{:.0%}"}))
    st.caption("Honesty notes: Steam's 'Recommended' flag is the author's recommendation, not an independent sentiment label; the aspect "
               "analysis is a transparent dictionary method, not a neural ABSA model. See **Methodology**.")


# ============================================================================= GAME COMPARISON
def render_comparison(over: pd.DataFrame, long: pd.DataFrame, min_n: int):
    st.subheader("Per-game overview")
    fmt = {c: "{:.0%}" for c in over.columns if "share" in c or "agreement" in c or c.endswith(("_low", "_high"))}
    st.dataframe(over.style.format(fmt, na_rep="–"))
    if {"recommended_ci_low", "text_positive_ci_low"} <= set(over.columns) and over["text_positive_share_of_classified"].notna().any():
        fig = P.e3_recommend_vs_text(over)
        st.pyplot(fig)
        P.plt.close(fig)
    if long is None or long.empty:
        st.info("No aspect mentions available for these games.")
        return
    long = long.assign(reliable=long["mentions"] >= min_n)
    neg = long.pivot(index="game", columns="aspect", values="negative_share").where(long.pivot(index="game", columns="aspect", values="reliable").fillna(False).astype(bool))
    cov = long.pivot(index="game", columns="aspect", values="coverage")
    st.subheader("Game × aspect")
    t1, t2, t3 = st.tabs(["Negative share", "Coverage", "Table"])
    with t1:
        fig = P.heatmap(neg, f"Share of reviews with a NEGATIVE verdict on the aspect (– = fewer than {min_n} mentions)", vmax=1)
        st.pyplot(fig)
        P.plt.close(fig)
    with t2:
        fig = P.heatmap(cov, "Coverage: share of the game's reviews that mention the aspect", cmap="Blues")
        st.pyplot(fig)
        P.plt.close(fig)
    with t3:
        cols = [c for c in ["game", "aspect", "mentions", "coverage", "positive_share", "negative_share", "negative_ci_low",
                            "negative_ci_high", "mixed_share", "reliable"] if c in long.columns]
        st.dataframe(long[cols].sort_values(["aspect", "game"]))
    chi = X.chi2_between_games(long, min_n)
    if len(chi):
        st.subheader("Are the differences between games statistically reliable?")
        st.caption("Chi-square test of independence (game × negative / not negative) per aspect, over games with enough mentions; "
                   "p-values Holm-adjusted across aspects; Cramér's V = effect size (≈0.1 small, 0.3 medium, 0.5 large).")
        st.dataframe(chi.round(4))
    st.caption("Automatic analysis of review text measures what reviewers write about, not the objective quality of a game. "
               "Small samples and keyword-based aspect detection limit the conclusions.")


def page_compare():
    st.header("Game comparison")
    src = st.radio("Data source", ["Research corpus (E3 results)", "My analysis runs"], horizontal=True, key="cmp_src")
    min_n = st.slider("Minimum reviews mentioning an aspect to treat it as reliable", 5, 200, 30)
    if src.startswith("Research"):
        over, long = result("e3_games_overview.csv"), result("e3_game_aspects.csv")
        if over is None:
            st.info("No E3 results bundled. Run `python scripts/run_experiments.py`, or switch to 'My analysis runs'.")
            return
        man = result_manifest().get("e3", {}).get("config", {})
        st.caption(f"Sample: {man.get('sample', 'natural sample')}. Text model: {man.get('classifier', '')}. Aspect engine: "
                   f"{(man.get('scorer') or {}).get('name', '?')}.")
        render_comparison(over, long, min_n)
        mon = result("e3_monthly.csv")
        if mon is not None and mon["month"].nunique() >= 2:
            with st.expander("Reviews per month in the sample (the sample holds the most recent reviews, so the window is short)"):
                st.line_chart(mon.pivot(index="month", columns="game", values="reviews"))
        return
    runs = store.list_runs()
    if runs.empty:
        st.info("No analysis runs yet. Import reviews of 2-6 games (Data import → Steam) and run an analysis for each on **Datasets & runs**.")
        return
    runs = runs[runs["aspect_profile"] != "none"]
    lab = {r: f"{(pn if isinstance(pn, str) else dn)} · {mn} · {c[:16]}" for r, pn, dn, mn, c in
           zip(runs["run_id"], runs["product_name"], runs["dataset_name"], runs["model_name"], runs["created_at"])}
    pick = st.multiselect("Choose 2-6 analysis runs (one per game)", list(lab), format_func=lab.get, max_selections=6, key="cmp_runs")
    if len(pick) < 2:
        st.info("Select at least two runs.")
        return
    sums = []
    for rid in pick:
        run = store.get_run(rid) or {}
        meta = next((m for m in models_available if m["model_id"] == run.get("model_id")), None)
        classes = meta["classes"] if meta else ["Negative", "Positive"]
        frame = store.get_run_frame(rid)
        sums.append(A.game_summary(frame, store.get_aspects(rid), classes, name=lab[rid].split(" · ")[0], min_mentions=min_n,
                                   ece=(meta or {}).get("metrics", {}).get("ece")))
    names = [s_["game"] for s_ in sums]
    if len(set(names)) < len(names):
        for i, s_ in enumerate(sums):
            s_["game"] = f"{s_['game']} ({pick[i][-4:]})"
    over, _, _ = A.comparison_tables(sums)
    over = over.rename(columns={"text_positive_share": "text_positive_share_of_classified"})
    for i, s_ in enumerate(sums):
        lo, hi = s_["kpis"].get("positive_share_ci95", (np.nan, np.nan))
        over.loc[i, "text_positive_ci_low"], over.loc[i, "text_positive_ci_high"] = lo, hi
    long = pd.concat([s_["aspects"].assign(game=s_["game"]) for s_ in sums if len(s_["aspects"])], ignore_index=True) \
        if any(len(s_["aspects"]) for s_ in sums) else pd.DataFrame()
    if over["recommended_share"].isna().all():
        over = over.drop(columns=[c for c in over.columns if c.startswith("recommended")])
    render_comparison(over, long, min_n)
    st.download_button("Download comparison (CSV)", long.to_csv(index=False).encode("utf-8"), "game_comparison.csv", "text/csv")


# ============================================================================= EXPERIMENTS
def zip_results() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(settings.results_dir.glob("*")):
            if p.suffix in (".csv", ".json", ".png"):
                z.write(p, p.name)
    return buf.getvalue()


def page_experiments():
    st.header("Experiments")
    man = result_manifest()
    if not man:
        st.info("No experiment results found in `results/`. Reproduce them with:\n\n"
                "`python scripts/collect_steam_corpus.py` then `python scripts/run_experiments.py`.")
    else:
        env = man.get("environment", {})
        st.caption(f"Computed {str(man.get('created_at', '?'))[:19]} UTC · Python {env.get('python')} · scikit-learn {env.get('sklearn')} · "
                   f"vaderSentiment {env.get('vaderSentiment') or 'not installed'} · app {env.get('app')}")
        st.download_button("Download all result tables and figures (ZIP)", zip_results(), "msa_results.zip", "application/zip")
    tab_d, tab1, tab2, tab3, tab_r = st.tabs(["Data", "E1 · models", "E2 · aspect detection", "E3 · games", "Re-run on my data"])
    with tab_d:
        c = man.get("corpus")
        if c:
            st.write(f"**Source:** Steam Web API `GetAppReviews/v1`, English reviews, collected {str(c.get('collected_at'))[:10]}. "
                     f"**{c.get('raw_rows', 0):,}** reviews collected, **{c.get('kept_rows', 0):,}** kept after cleaning "
                     f"(min. {c.get('min_words')} words; {c.get('language_filter')}; duplicates removed across the whole corpus).")
            for name, title in (("corpus_exclusions.csv", "Exclusions per game (counts, in processing order)"), ("corpus_stats.csv", "Corpus statistics")):
                d = result(name)
                if d is not None:
                    st.write(f"**{title}**")
                    st.dataframe(d)
            st.caption("Raw review texts are kept only on the author's computer (data/steam_corpus/) and are not published.")
    with tab1:
        e1 = result("e1_summary.csv")
        if e1 is None:
            st.info("E1 not run yet.")
        else:
            cfg = man.get("e1", {}).get("config", {})
            st.write(f"**Task:** predict the Steam recommendation (`voted_up`) from the review text — {cfg.get('target', '')}. "
                     f"Seeds {cfg.get('seeds')}; split 70/15/15 stratified by game × label; validation is used only for the "
                     "abstention threshold. **Leave-one-game-out:** train on 7 games, test on the 8th.")
            st.warning("Recommendation ≠ text sentiment: a reviewer can recommend a game while complaining in the text. "
                       "These metrics measure agreement with the recommendation flag.")
            show_cols = ["model", "split", "runs", "macro_f1_mean", "macro_f1_std", "balanced_accuracy_mean", "f1_neg_mean",
                         "f1_pos_mean", "roc_auc_mean", "ece_mean", "train_seconds_mean", "inference_ms_per_1000_mean", "model_size_kb_mean"]
            st.dataframe(e1[[c for c in show_cols if c in e1.columns]].round(4))
            show_png("e1_macro_f1.png")
            show_png("e1_confusion_matrices.png", "Confusion matrices, random split (first seed)")
            show_png("e1_per_game_logreg.png", "Same game: random-split test items vs. never-seen-game evaluation")
            pg = result("e1_random_vs_logo_per_game.csv")
            if pg is not None:
                with st.expander("Per-game macro-F1: random split vs leave-one-game-out"):
                    st.dataframe(pg.round(4))
            runs = result("e1_random_runs.csv")
            if runs is not None:
                with st.expander("All individual runs (per seed / per held-out game)"):
                    st.dataframe(pd.concat([runs, result("e1_logo_runs.csv")], ignore_index=True).drop(columns=["cm"], errors="ignore").round(4))
    with tab2:
        e2 = result("e2_summary.csv")
        if e2 is None:
            st.info("E2 not run yet.")
        else:
            cfg = man.get("e2", {}).get("config", {})
            src = cfg.get("source", X.BENCH_SOURCE)
            st.write(f"**Benchmark:** [{src['name']}]({src['url']}) — {src['size']}, licence {src['license']}; {src['annotation']}. "
                     "Only aspect **presence** is evaluated (the benchmark has no per-aspect sentiment).")
            st.write("**Mapping** of system aspects to benchmark aspects: " +
                     "; ".join(f"{k} → {v}" for k, v in cfg.get("mapping", X.ASPECT_MAP).items()) +
                     ". Not evaluated: benchmark 'Recommended' and 'Suggestion'; system 'Multiplayer' and 'Content'.")
            st.dataframe(e2.round(4))
            show_png("e2_f1_per_aspect.png")
            per = result("e2_per_aspect.csv")
            if per is not None:
                with st.expander("Per-aspect precision / recall / F1"):
                    st.dataframe(per.round(3))
            kw = result("e2_keyword_errors.csv")
            if kw is not None and len(kw):
                with st.expander("Error analysis: keywords that caused false positives"):
                    m = st.selectbox("Method", list(dict.fromkeys(kw["method"])), key="e2kw")
                    st.dataframe(kw[kw["method"] == m].head(30).round(3))
            ex = result("e2_error_examples.csv")
            if ex is not None and len(ex):
                with st.expander("Error examples (excerpts from the CC BY 4.0 benchmark)"):
                    st.dataframe(ex)
    with tab3:
        over = result("e3_games_overview.csv")
        if over is None:
            st.info("E3 not run yet.")
        else:
            show_png("e3_heatmap_negative_share.png")
            show_png("e3_recommend_vs_text.png")
            chi = result("e3_chi2_tests.csv")
            if chi is not None and len(chi) and "p_value" in chi:
                st.write("**Between-game differences per aspect** (chi-square, Holm-adjusted)")
                st.dataframe(chi.round(4))
            st.caption("Interactive version: **Game comparison** page.")
    with tab_r:
        st.write("Re-run the E1 model comparison (random split vs leave-one-game-out) on datasets stored in this app. "
                 "Each selected dataset is treated as one game; datasets need recommendation labels (e.g. fetched from Steam).")
        ds = store.list_datasets()
        cand = []
        for _, r in ds.iterrows():
            smy = store.get_dataset(r["dataset_id"])["summary"]
            if len(smy.get("label_distribution", {})) >= 2 and smy.get("labeled_rows", 0) >= 40:
                cand.append(r["dataset_id"])
        if len(cand) < 2:
            st.info("Need at least two labelled datasets (≥ 40 labelled reviews each, both classes present).")
            return
        names = ds.set_index("dataset_id")
        sel = st.multiselect("Datasets (= games)", cand, default=cand[:6], format_func=lambda d: f"{names.loc[d, 'product_name'] or names.loc[d, 'name']} ({d})",
                             max_selections=8)
        kinds = st.multiselect("Models", list(M.MODEL_KINDS), default=["logreg", "nb", "svm_cal"], format_func=M.MODEL_KINDS.get)
        seed = st.number_input("Seed", 0, 10_000, settings.random_state)
        if st.button("Run E1 on selected datasets", type="primary") and len(sel) >= 2 and kinds:
            parts = []
            for d in sel:
                rv = store.get_reviews(d)
                parts.append(rv.assign(game=names.loc[d, "product_name"] or names.loc[d, "name"]))
            raw = pd.concat(parts, ignore_index=True)
            try:
                prep = X.prepare_corpus(raw, require_english=False)
                with st.spinner("Training and evaluating..."):
                    r = X.run_e1(prep.df, seeds=(int(seed),), kinds=kinds, keep_models_seed=None)
            except ValueError as exc:
                st.error(f"Could not run the experiment: {exc}")
                return
            eid = store.save_experiment(f"E1 in-app seed={seed}", {"datasets": sel, "models": kinds, "seed": int(seed), **r["config"]},
                                        {"summary": r["summary"].to_dict("records")})
            st.session_state["e1_inapp"] = {"summary": r["summary"], "excl": prep.exclusions, "eid": eid}
        res = st.session_state.get("e1_inapp")
        if res:
            st.success(f"Experiment {res['eid']} saved.")
            st.dataframe(res["excl"])
            st.dataframe(res["summary"].round(4))
            fig = P.e1_model_comparison(res["summary"])
            st.pyplot(fig)
            P.plt.close(fig)
            st.download_button("Download summary (CSV)", res["summary"].to_csv(index=False).encode("utf-8"), "e1_inapp_summary.csv", "text/csv")


# ============================================================================= ANNOTATION
def page_annotation():
    st.header("Manual annotation (validation sample)")
    st.caption(N.LIMITATION)
    ds = store.list_datasets()
    if ds.empty:
        st.info("Import a dataset first.")
        return
    dsid = st.selectbox("Dataset to annotate", ds["dataset_id"], format_func=lambda d: f"{ds.set_index('dataset_id').loc[d, 'name']} ({d})", key="ann_ds")
    reviews = store.get_reviews(dsid)
    c = st.columns(3)
    annotator = c[0].text_input("Annotator name", "annotator1")
    n = c[1].number_input("Sample size", 10, 300, 120, 10, help="100-150 reviews are enough for an indicative check (± about 8-9 percentage points).")
    seed = c[2].number_input("Sample seed", 0, 10_000, 42)
    sample = N.draw_sample(reviews, int(n), int(seed))
    ann = store.get_annotations(dsid)
    mine = ann[ann["annotator"] == annotator] if len(ann) else ann
    done = set(mine["review_id"].astype(str)) if len(mine) else set()
    todo = [r for r in sample if r not in done]
    st.progress(min(1.0, len(done & set(sample)) / max(len(sample), 1)), f"{len(done & set(sample))} of {len(sample)} annotated")
    aspects = list(PROFILES["Video games"])
    if todo:
        rid = todo[0]
        row = reviews[reviews["review_id"].astype(str) == rid].iloc[0]
        st.markdown("**Review** (system predictions are hidden on purpose):")
        st.info(str(row["text"])[:4000])
        overall = st.radio("Overall sentiment expressed in the TEXT", N.OVERALL, horizontal=True, key=f"ov_{rid}")
        mentioned = st.multiselect("Aspects the reviewer talks about", aspects, key=f"asp_{rid}")
        asp_lab = {a: st.selectbox(f"Sentiment towards: {a}", N.ASPECT_SENTIMENTS, key=f"as_{rid}_{a}") for a in mentioned}
        note = st.text_input("Note (optional)", "", key=f"note_{rid}")
        b1, b2 = st.columns(2)
        if b1.button("Save and next", type="primary"):
            store.save_annotation(dsid, rid, annotator, overall, asp_lab, note)
            st.rerun()
        if b2.button("Skip (unreadable / not a review)"):
            store.save_annotation(dsid, rid, annotator, "Unclear", {}, "skipped")
            st.rerun()
    else:
        st.success("The sample is fully annotated.")
    if len(mine):
        st.subheader("Evaluation against the annotations")
        runs = store.list_runs(dsid)
        frame = asp = None
        if len(runs):
            rid_run = st.selectbox("Analysis run to evaluate", runs["run_id"], key="ann_run")
            frame, asp = store.get_run_frame(rid_run), store.get_aspects(rid_run)
        ev = N.evaluate(mine, reviews, frame, asp, aspects)
        st.write(f"Annotated reviews: **{ev['n']}** · distribution {ev['overall_distribution']}")
        for key_, title in (("supplied_vs_manual", "Steam recommendation vs manual text sentiment (RQ5)"),
                            ("model_vs_manual", "Text classifier vs manual text sentiment")):
            r = ev.get(key_)
            if r:
                st.write(f"**{title}:** agreement {r['agreement']:.1%} (95% CI {r['ci95'][0]:.1%}-{r['ci95'][1]:.1%}), "
                         f"Cohen's κ = {r['cohen_kappa']:.2f}, n = {r['n']} (Positive/Negative only; Mixed/Neutral/Unclear excluded)")
        st.write("Manual label by supplied label (counts):")
        st.dataframe(pd.DataFrame(ev["manual_by_supplied_label"]).fillna(0).astype(int))
        if "aspects" in ev:
            st.write("Aspect detection and aspect sentiment vs manual annotation:")
            st.dataframe(ev["aspects"].round(3))
        exp = mine.drop(columns=["aspects"], errors="ignore")
        st.download_button("Download annotations (CSV)", exp.to_csv(index=False).encode("utf-8"), f"annotations_{dsid}.csv", "text/csv")


PAGE_FUNCS = {"Start": page_start, "Overview": page_overview, "Single review": page_single, "Data import": page_import,
              "Datasets & runs": page_datasets, "Aspect analytics": page_aspects, "Game comparison": page_compare,
              "Experiments": page_experiments, "Benchmarking": page_bench, "Annotation": page_annotation,
              "Reports & export": page_reports, "Methodology": page_method}
try:
    PAGE_FUNCS.get(page, page_start)()
except (StorageError, M.ModelLoadError, S.SteamError, D.DatasetError) as exc:
    st.error(str(exc))
except Exception:  # noqa: BLE001  last-resort guard: no tracebacks for ordinary users; details go to the server log
    if os.environ.get("MSA_RAISE_ERRORS"):
        raise
    log.exception("unhandled error on page %s", page)
    st.error("Something went wrong on this page. The details were written to the application log. "
             "Try again, or reload the page.")
