from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from media_sentiment import analytics as A
from media_sentiment import annotation as N
from media_sentiment import datasets as D
from media_sentiment import experiments as X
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
from media_sentiment.storage import StorageError, Store
from media_sentiment.ui import charts as CH
from media_sentiment.ui import components as C
from media_sentiment.ui import i18n as L
from media_sentiment.ui.theme import NEG, POS, PRIMARY, UNC

log = get_logger("app")
st.set_page_config(page_title="Media Sentiment Analytics", page_icon="📊", layout="wide", initial_sidebar_state="auto")


def _secrets_to_env() -> None:
    try:
        items = dict(st.secrets)
    except Exception:  # noqa: BLE001
        return
    for k, v in items.items():
        if (k.startswith("MSA_") or k == "STEAM_API_KEY") and isinstance(v, (str, int, float)):
            os.environ.setdefault(k, str(v))


_secrets_to_env()
C.inject_css()

SAMPLES = {
    "Приклад: позитивний": "The graphics are stunning and the gameplay is incredibly satisfying.",
    "Приклад: негативний": "Constant crashes and terrible servers, it is unplayable.",
    "Приклад: змішаний": "The story is excellent, but the game crashes constantly and the price is too high.",
    "Приклад: фільм": "The acting was superb but the pacing dragged and the ending was disappointing.",
}
RTYPE = {"all": "Усі", "positive": "Лише рекомендовані", "negative": "Лише нерекомендовані"}
ORDER = {"recent": "Найновіші", "updated": "Нещодавно оновлені", "helpful": "Найкорисніші"}
FREQ = {"D": "День", "W": "Тиждень", "M": "Місяць"}


@st.cache_resource(show_spinner=False)
def get_store() -> Store:
    return Store()


@st.cache_resource(show_spinner="Завантаження моделі…")
def load_pipe(model_id: str):
    return M.load_model(model_id)


def get_predictor(model_id: str, threshold: float | None = None) -> M.Predictor:
    pipe, meta = load_pipe(model_id)
    return M.Predictor(pipe, meta, threshold)


def steam_key() -> str | None:
    key = os.environ.get(get_settings().steam_api_key_env)
    if key:
        return key
    try:
        return st.secrets.get(get_settings().steam_api_key_env)
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=3600, show_spinner="Отримуємо відгуки зі Steam…", max_entries=32)
def cached_steam_fetch(appid: str, max_n: int, rtype: str, lang: str, fname: str, ds_, de_, key):
    return S.fetch_reviews(appid, max_reviews=max_n, review_type=rtype, language=lang, filter_name=fname,
                           date_start=ds_, date_end=de_, api_key=key)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_game_name(appid: str):
    return S.fetch_game_name(appid)


settings = get_settings()
try:
    store = get_store()
except StorageError as exc:
    st.error(f"Не вдалося відкрити локальну базу даних: {exc}")
    st.stop()


def model_label(m: dict) -> str:
    ds = m.get("dataset", {})
    if ds.get("kind") == "synthetic_fixture":
        tail = "синтетичні дані"
    elif m.get("_origin") == "demo":
        tail = "Steam, 8 ігор"
    else:
        tail = f"{ds.get('name', '—')}, {str(m.get('created_at', ''))[:10]}"
    return f"{L.model(m['name'])} · {tail}"


models_available = M.list_models()
model_labels = {m["model_id"]: model_label(m) for m in models_available}


def goto(page_id: str) -> None:
    st.session_state["_goto"] = page_id


if "_goto" in st.session_state:
    st.session_state["nav"] = st.session_state.pop("_goto")
if st.session_state.get("nav") not in L.PAGES:
    st.session_state["nav"] = "home"


with st.sidebar:
    st.markdown('<div class="msa-brand">Media <span>Sentiment</span> Analytics</div>'
                '<div class="msa-brand-sub">Аналіз відгуків про відеоігри</div>', unsafe_allow_html=True)
    page = st.radio("Navigate", list(L.PAGES), format_func=L.PAGES.get, key="nav", label_visibility="collapsed")
    st.divider()
    if models_available:
        _kind_order = {"svm_cal": 0, "logreg": 1, "nb": 2, "rf": 3}
        research = sorted([m for m in models_available if m.get("_origin") == "demo"], key=lambda m: _kind_order.get(m["kind"], 9))
        own = [m for m in models_available if m.get("_origin") != "demo"]
        own = sorted(own, key=lambda m: (m["dataset"].get("kind") == "synthetic_fixture", ""))  # синтетична модель — в кінці
        show_own = bool(st.session_state.get("show_own_models")) or not research
        shown = research + (own if show_own else [])
        shown_labels = {m["model_id"]: model_labels[m["model_id"]] for m in shown}
        ids = list(shown_labels)
        default = next((i for i, m in enumerate(shown) if m.get("_origin") == "demo" and m["kind"] == "svm_cal"), 0)
        active_id = st.selectbox("Модель класифікації", ids, index=default, format_func=shown_labels.get,
                                 help="За замовчуванням — моделі дослідження, навчені на корпусі 8 ігор Steam. "
                                      "Використовується для перевірки відгуку та нових запусків аналізу.")
        if own and research:
            st.checkbox(f"Показати власні моделі ({len(own)})", key="show_own_models",
                        help="Моделі, навчені на сторінці «Навчання моделей».")
        active_meta = next(m for m in models_available if m["model_id"] == active_id)
        if active_meta["dataset"].get("kind") == "synthetic_fixture":
            st.warning("Модель навчено на синтетичних даних — лише для демонстрації інтерфейсу.")
        with st.expander("Поріг невизначеності"):
            use_custom_thr = st.checkbox("Змінити поріг", value=False,
                                         help="Прогнози з упевненістю нижче порогу позначаються як «Невизначено».")
            thr_override = st.slider("Поріг", 0.50, 0.99, float(active_meta.get("abstain_threshold", 0.5)), 0.01) if use_custom_thr else None
    else:
        active_id, active_meta, thr_override, shown_labels = None, None, None, {}
        st.info("Ще немає навченої моделі — створіть її на сторінці «Навчання моделей».")
    sc = scorer_status()
    st.caption(f"Тональність аспектів: {L.scorer(sc['name'])}")
    if settings.is_cloud:
        st.caption("Публічна демо-версія: завантажені дані зберігаються тимчасово.")


def need_model() -> bool:
    if not active_id:
        st.info("Немає доступної моделі. Навчіть її на сторінці «Навчання моделей».")
        return False
    return True


def results_file(name: str):
    p = settings.results_dir / name
    return p if p.exists() else None


@st.cache_data(show_spinner=False)
def read_result(name: str, mtime: float) -> pd.DataFrame:  # mtime у ключі кешу: після нового запуску експериментів дані перечитуються
    try:
        return pd.read_csv(settings.results_dir / name)
    except pd.errors.EmptyDataError:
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


def run_options() -> dict[str, str]:
    runs = store.list_runs()
    out = {}
    for r in runs.itertuples():
        name = r.product_name if isinstance(r.product_name, str) and r.product_name else r.dataset_name
        out[r.run_id] = f"{name} · {L.model(r.model_name)} · {L.reviews(r.n_reviews)} · {str(r.created_at)[:16].replace('T', ' ')}"
    return out


def save_steam(res, appid: str, name: str, lang: str, rtype: str) -> tuple[str, int]:
    prep = D.prepare_dataset(S.pseudonymise_ids(res.df, appid),
                             {"text": "text", "label": "label", "published_at": "published_at", "review_id": "review_id",
                              "playtime_hours": "playtime_hours", "votes_helpful": "votes_helpful"}, drop_duplicates=False)
    existing = store.list_datasets()
    match = existing[(existing["source"] == "steam_api") & (existing["product_id"] == str(appid))]
    if len(match):
        dsid = match.iloc[0]["dataset_id"]
        return dsid, store.append_reviews(dsid, prep.df)
    dsid, _ = store.add_dataset(prep.df, name=f"{name} (Steam)", source="steam_api", summary=prep.summary, product_id=str(appid),
                                product_name=name, provenance={"endpoint": S.ENDPOINT, "language": lang, "review_type": rtype,
                                                               "params": res.params, "query_summary": res.query_summary,
                                                               "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                                               "ids": "pseudonymised", "label": "Steam voted_up (recommendation)"})
    return dsid, len(prep.df)


def analyse_and_open(dsid: str) -> None:
    rid, _ = run_analysis(store, dsid, get_predictor(active_id, thr_override), profile_name="Video games")
    st.session_state["results_run"] = rid
    st.session_state["res_src"] = "mine"
    goto("results")
    st.rerun()


def _dmy(iso) -> str:
    """2026-11-14 → 14.11.2026."""
    t = pd.to_datetime(str(iso)[:10], errors="coerce")
    return t.strftime("%d.%m.%Y") if pd.notna(t) else str(iso)


def page_home():
    C.header("Media Sentiment Analytics",
             "Аналіз тональності та аспектів відгуків про відеоігри: що подобається гравцям, що вони критикують "
             "і наскільки надійні ці висновки.")
    with st.container(border=True):
        st.markdown("**Швидкий аналіз гри зі Steam**")
        link = st.text_input("Посилання на гру або App ID", "https://store.steampowered.com/app/1145360/Hades/", key="home_link")
        c2, c3, _ = st.columns([1.2, 1.6, 2.2], vertical_alignment="bottom")
        n = c2.selectbox("Відгуків", [100, 300, 500, 1000], index=1, key="home_n")
        go = c3.button("Аналізувати", type="primary", key="home_go", disabled=not active_id, width="stretch")
        if go:
            try:
                appid = str(S.validate_app_id(link))
                res = cached_steam_fetch(appid, int(n), "all", "english", "recent", None, None, steam_key())
                if res.df.empty:
                    st.warning("Steam не повернув відгуків для цієї гри.")
                else:
                    name = cached_game_name(appid) or f"App {appid}"
                    with st.spinner("Аналізуємо відгуки…"):
                        dsid, _ = save_steam(res, appid, name, "english", "all")
                        analyse_and_open(dsid)
            except S.SteamError as exc:
                st.error(str(exc))
        st.caption("Отримання та аналіз займають 10–30 секунд. Якщо Steam недоступний, скористайтеся готовими результатами нижче.")

    man = result_manifest()
    c = man.get("corpus")
    if c:
        e1, e2 = result("e1_summary.csv"), result("e2_summary.csv")
        best = None
        if e1 is not None and len(e1):
            b = e1[(e1["split"] == "logo") & (e1["model"] != "Majority baseline")].sort_values("macro_f1_mean", ascending=False)
            best = b.iloc[0] if len(b) else None
        v2 = None
        if e2 is not None and len(e2):
            d = e2[e2["method"].str.startswith("Dictionary v2") & e2["evaluated_on"].str.startswith("test")]
            v2 = d.iloc[0] if len(d) else None
        st.subheader("Дослідження на реальних відгуках Steam")
        C.kpis([
            {"label": "Відгуків проаналізовано", "value": L.num(c.get("kept_rows")), "sub": f"зібрано {L.num(c.get('raw_rows'))}"},
            {"label": "Ігор", "value": len(c.get("games", [])), "sub": "8 жанрів"},
            {"label": "Якість на нових іграх", "value": L.num(best["macro_f1_mean"], 3) if best is not None else "–",
             "sub": f"macro-F1, {L.model(best['model'])}" if best is not None else None,
             "help": "Модель тестується на грі, якої не бачила під час навчання (leave-one-game-out)."},
            {"label": "Виявлення аспектів", "value": L.num(v2["macro_f1"], 3) if v2 is not None else "–",
             "sub": "macro-F1 на еталонному наборі", "help": "Словник аспектів v2 на 200 тестових відгуках відкритого набору (E2)."},
        ])
    st.subheader("З чого почати")
    tiles = [("Результати (демо)", "Тональність і аспекти для 8 ігор без завантаження даних.", "results", "demo"),
             ("Порівняння ігор", "Теплова карта «гра × аспект» і статистичні тести.", "compare", None),
             ("Перевірка відгуку", "Тональність одного відгуку та пояснення рішення моделі.", "single", None),
             ("Експерименти", "Порівняння моделей і перевірка якості аспектного аналізу.", "experiments", None)]
    for row in (tiles[:2], tiles[2:]):
        cols = st.columns(2)
        for col, (t, d, target, src) in zip(cols, row):
            with col:
                st.markdown(f'<div class="msa-tile"><div class="t">{t}</div><div class="d">{d}</div></div>', unsafe_allow_html=True)
                st.button("Відкрити", key=f"tile_{target}", on_click=_open, args=(target, src))
    over = result("e3_games_overview.csv")
    if over is not None and len(over):
        st.subheader("Ігри дослідницького корпусу")
        t = over[["game", "genre", "reviews", "recommended_share", "text_positive_share_of_classified", "most_negative_reliable_aspect"]].copy()
        t["most_negative_reliable_aspect"] = t["most_negative_reliable_aspect"].map(lambda a: L.aspect(a) if isinstance(a, str) else "—")
        t["genre"] = t["genre"].map(L.genre)
        C.table(t, {"game": C.text_col("Гра"), "genre": C.text_col("Жанр"),
                    "reviews": C.num_col("Відгуків", help="Природна вибірка: найновіші відгуки гри"),
                    "recommended_share": C.bar_col("Рекомендують у Steam"),
                    "text_positive_share_of_classified": C.bar_col("Позитивні (модель)", "Частка позитивних серед упевнено класифікованих"),
                    "most_negative_reliable_aspect": C.text_col("Найбільше критики",
                                                                 "Аспект з найбільшою часткою негативу серед надійно оцінених (≥ 30 згадок)")})
        if c:
            st.caption(f"У таблиці — природна вибірка ({L.reviews(int(t['reviews'].sum()))}). Загальні {L.num(c.get('kept_rows'))} "
                       "відгуків корпусу включають також збалансовану вибірку (порівну рекомендованих і нерекомендованих).")
        C.note("«Рекомендую» у Steam — рішення автора відгуку, а не розмічена тональність тексту, тому показники моделі та Steam відрізняються.")


def _open(target: str, src: str | None = None) -> None:
    if src:
        st.session_state["res_src"] = src
    goto(target)


def page_import():
    C.header("Завантаження відгуків", "Отримайте відгуки зі Steam за посиланням на гру або завантажте власний файл CSV / JSON.")
    tab_steam, tab_file = st.tabs(["Steam", "Файл CSV / JSON"])
    with tab_steam:
        c = st.columns([4, 1.3])
        app_id = c[0].text_input("Посилання на гру в Steam або App ID", "1145360",
                                 help="Наприклад: https://store.steampowered.com/app/1145360/Hades/ або 730 (Counter-Strike 2).")
        max_n = c[1].number_input("Кількість відгуків", 20, settings.max_steam_reviews, min(300, settings.max_steam_reviews), 20)
        with st.expander("Додаткові параметри"):
            d = st.columns(4)
            rtype = d[0].selectbox("Відгуки", list(RTYPE), format_func=RTYPE.get)
            fname = d[1].selectbox("Порядок", list(ORDER), format_func=ORDER.get)
            lang = d[2].text_input("Мова (код Steam)", "english", help="Моделі навчено на англійських відгуках.")
            use_dates = d[3].checkbox("Лише за період")
            dr = st.date_input("Період", (pd.Timestamp.now() - pd.Timedelta(days=30), pd.Timestamp.now())) if use_dates else None
        if st.button("Отримати відгуки", type="primary"):
            try:
                ds_, de_ = (None, None)
                if use_dates and isinstance(dr, tuple) and len(dr) == 2:
                    ds_, de_ = int(pd.Timestamp(dr[0], tz="UTC").timestamp()), int((pd.Timestamp(dr[1], tz="UTC") + pd.Timedelta(days=1)).timestamp())
                appid = S.validate_app_id(app_id)
                res = cached_steam_fetch(str(appid), int(max_n), rtype, lang, fname, ds_, de_, steam_key())
                st.session_state["steam_fetch"] = {"res": res, "app_id": str(appid), "name": cached_game_name(str(appid)) or f"App {appid}",
                                                   "lang": lang, "type": rtype}
            except S.SteamError as exc:
                st.session_state.pop("steam_fetch", None)
                st.error(str(exc))
        sf = st.session_state.get("steam_fetch")
        if sf:
            res = sf["res"]
            q = res.query_summary or {}
            st.subheader(sf["name"])
            C.kpis([{"label": "Отримано відгуків", "value": L.num(len(res.df)), "sub": f"сторінок: {res.pages}"},
                    {"label": "Оцінка в Steam", "value": L.steam_score(q.get("review_score_desc")), "sub": "загальна для цієї мови"},
                    {"label": "Рекомендують у вибірці", "value": L.pct((res.df["label"] == "Positive").mean()) if len(res.df) else "–",
                     "sub": f"з {L.num(len(res.df))} отриманих", "accent": POS},
                    {"label": "Усього відгуків у Steam", "value": L.num((q.get("total_positive") or 0) + (q.get("total_negative") or 0)),
                     "sub": f"позитивних {L.num(q.get('total_positive'))} · негативних {L.num(q.get('total_negative'))}", "accent": NEG}])
            if len(res.df):
                prev = res.df[["text", "label", "published_at", "playtime_hours"]].head(30).copy()
                prev["label"] = prev["label"].map({"Positive": "Рекомендує", "Negative": "Не рекомендує"})
                C.table(prev, {"text": C.text_col("Відгук", width="large"), "label": C.text_col("Steam"),
                               "published_at": st.column_config.DatetimeColumn("Дата", format="DD.MM.YYYY"),
                               "playtime_hours": C.num_col("Годин у грі", "%.1f")}, height=280)
                C.note("Мітка Steam — рекомендація автора, а не тональність тексту. Отримано найновіші відгуки; їхні пропорції можуть "
                       "відрізнятися від загальної оцінки гри.")
                b1, b2, _ = st.columns([1.6, 1.2, 3])
                if b1.button("Зберегти та проаналізувати", type="primary", disabled=not active_id):
                    with st.spinner("Аналізуємо відгуки…"):
                        dsid, _ = save_steam(res, sf["app_id"], sf["name"], sf["lang"], sf["type"])
                        analyse_and_open(dsid)
                if b2.button("Лише зберегти"):
                    dsid, added = save_steam(res, sf["app_id"], sf["name"], sf["lang"], sf["type"])
                    st.success(f"Збережено: {L.reviews(added)} у наборі «{sf['name']}».")
    with tab_file:
        up = st.file_uploader("Файл із відгуками", type=["csv", "tsv", "txt", "json", "jsonl"],
                              help="Потрібна колонка з текстом відгуку; мітка, дата та інші поля — за бажанням.")
        if up is None:
            return
        raw = up.getvalue()
        fid = hashlib.sha256(raw).hexdigest()[:12]
        if st.button("Прочитати файл"):
            try:
                st.session_state["imp"] = {"fid": fid, "name": up.name, "raw_df": D.read_table(raw, up.name)}
            except D.DatasetError as exc:
                st.session_state.pop("imp", None)
                st.error(str(exc))
        imp = st.session_state.get("imp")
        if imp and imp["fid"] == fid:
            raw_df = imp["raw_df"]
            st.caption(f"Прочитано рядків: {L.num(len(raw_df))}")
            C.table(raw_df.head(8))
            sug = D.suggest_mapping(raw_df)
            none = ["(немає)"]
            mp = {}
            cc = st.columns(3)
            fields = [("text", "Текст відгуку *"), ("label", "Мітка (тональність / рекомендація)"), ("published_at", "Дата"),
                      ("review_id", "Ідентифікатор"), ("playtime_hours", "Ігровий час"), ("votes_helpful", "Голоси «корисно»")]
            for i, (fld, lab) in enumerate(fields):
                opts = none + list(raw_df.columns)
                idx = opts.index(sug[fld]) if sug.get(fld) in opts else 0
                v = cc[i % 3].selectbox(lab, opts, index=idx, key=f"map_{fld}_{fid}")
                mp[fld] = None if v == "(немає)" else v
            drop = st.checkbox("Видалити дублікати відгуків", True)
            if st.button("Перевірити дані"):
                try:
                    st.session_state["prepared"] = {"fid": fid, "p": D.prepare_dataset(raw_df, mp, drop_duplicates=drop), "name": imp["name"]}
                except D.DatasetError as exc:
                    st.session_state.pop("prepared", None)
                    st.error(str(exc))
        prep = st.session_state.get("prepared")
        if prep and prep["fid"] == fid:
            s = prep["p"].summary
            C.kpis([{"label": "Буде збережено", "value": L.num(s["rows_kept"])},
                    {"label": "Порожні", "value": L.num(s["missing_reviews"])},
                    {"label": "Дублікати", "value": L.num(s["duplicate_reviews"])},
                    {"label": "Непридатні", "value": L.num(s["unprocessable_rows"])},
                    {"label": "Середня довжина", "value": f"{L.num(s['avg_text_chars'])} симв."}])
            labels = {L.sentiment(k): v for k, v in (s["label_distribution"] or {}).items()}
            st.caption(f"Мітки: {labels or 'немає'} · дати: {'є' if s['has_timestamps'] else 'немає'}")
            for w in prep["p"].warnings:
                st.warning(w)
            n1, n2, n3 = st.columns(3)
            name = n1.text_input("Назва набору", prep["name"])
            pname = n2.text_input("Назва гри / продукту", "")
            cat = n3.selectbox("Категорія", list(PROFILES) + ["Other"], format_func=lambda x: L.PROFILES.get(x, x))
            if st.button("Зберегти набір даних", type="primary"):
                dsid, created = store.add_dataset(prep["p"].df, name=name or prep["name"], source="file_import", summary=s,
                                                  product_name=pname or None, media_category=cat,
                                                  provenance={"filename": prep["name"], "file_sha256_prefix": fid})
                (st.success if created else st.info)("Набір даних збережено." if created else "Такий набір уже існує — дублікат не створено.")


def page_datasets():
    C.header("Набори даних", "Збережені відгуки та запуски аналізу. Оберіть набір і модель, щоб отримати результати.")
    ds = store.list_datasets()
    if ds.empty:
        st.info("Наборів даних ще немає.")
        st.button("Завантажити відгуки", type="primary", on_click=goto, args=("import",))
        return
    view = ds.assign(source=ds["source"].map(lambda s: L.SOURCE.get(s, s)), created_at=ds["created_at"].str[:16].str.replace("T", " "))
    C.table(view[["name", "source", "product_name", "n_reviews", "n_runs", "created_at"]],
            {"name": C.text_col("Набір даних"), "source": C.text_col("Джерело"), "product_name": C.text_col("Гра / продукт"),
             "n_reviews": C.num_col("Відгуків"), "n_runs": C.num_col("Запусків аналізу"), "created_at": C.text_col("Створено")})
    names = ds.set_index("dataset_id")["name"].to_dict()
    dsid = st.selectbox("Набір даних", ds["dataset_id"], format_func=names.get)
    info = store.get_dataset(dsid)
    labels = {L.sentiment(k): v for k, v in (info["summary"].get("label_distribution") or {}).items()}
    st.caption(f"Джерело: {L.SOURCE.get(info['source'], info['source'])} · мітки: "
               f"{', '.join(f'{k.lower()} — {L.num(v)}' for k, v in labels.items()) or 'немає'}")

    st.subheader("Запустити аналіз")
    if need_model():
        c = st.columns([3, 2, 2])
        mid = c[0].selectbox("Модель", list(shown_labels), index=list(shown_labels).index(active_id), format_func=shown_labels.get, key="run_model")
        prof_name = c[1].selectbox("Аспекти", ["(none)"] + list(PROFILES), format_func=lambda x: "Без аспектів" if x == "(none)" else L.PROFILES.get(x, x),
                                   index=1 if info["media_category"] in ("Video games", None) else 2)
        force = c[2].checkbox("Повторити, навіть якщо вже є", help="Створити новий запуск з тими самими параметрами.")
        custom_profile, label_for_run = None, (None if prof_name == "(none)" else prof_name)
        if prof_name != "(none)":
            base = PROFILES[prof_name]
            with st.expander("Налаштування аспектів"):
                enabled = st.multiselect("Увімкнені аспекти", list(base), default=list(base), format_func=L.aspect, placeholder="Оберіть…")
                merge_sel = st.multiselect("Об'єднати в один аспект", enabled, format_func=L.aspect, placeholder="Оберіть…")
                merge_name = st.text_input("Назва об'єднаного аспекту", "Технічні проблеми")
            merge = {merge_name: merge_sel} if len(merge_sel) > 1 and merge_name.strip() else None
            if len(enabled) != len(base) or merge:
                custom_profile = make_profile(base, enabled, merge)
                tag = hashlib.sha1(json.dumps(sorted(custom_profile)).encode()).hexdigest()[:6]
                label_for_run = f"{prof_name} (custom {tag})"
        if st.button("Запустити аналіз", type="primary"):
            pbar = st.progress(0.0, "Підготовка…")
            stage = {"Classifying reviews": "Класифікація відгуків", "Aspect analysis": "Аналіз аспектів", "Done": "Готово"}
            try:
                rid, created = run_analysis(store, dsid, get_predictor(mid, thr_override), profile_name=label_for_run, profile=custom_profile,
                                            force=force, progress=lambda f, m: pbar.progress(min(f, 1.0), stage.get(m, m)))
                pbar.empty()
                st.session_state["results_run"] = rid
                (st.success if created else st.info)("Аналіз виконано." if created else "Такий аналіз уже є — повторно не виконувався.")
                st.button("Відкрити результати", type="primary", on_click=_open_run, args=(rid,))
            except (StorageError, ValueError) as exc:
                pbar.empty()
                st.error(str(exc))

    runs = store.list_runs(dsid)
    st.subheader("Запуски аналізу")
    if runs.empty:
        st.caption("Для цього набору аналіз ще не запускався.")
    else:
        rv = runs.assign(model_name=runs["model_name"].map(L.model), aspect_profile=runs["aspect_profile"].map(lambda p: L.PROFILES.get(p, p)), scorer=runs["scorer"].map(L.scorer),
                         created_at=runs["created_at"].str[:16].str.replace("T", " "))
        C.table(rv[["created_at", "model_name", "n_reviews", "threshold", "aspect_profile", "scorer"]],
                {"created_at": C.text_col("Дата"), "model_name": C.text_col("Модель"), "n_reviews": C.num_col("Відгуків"),
                 "threshold": C.num_col("Поріг", "%.2f"), "aspect_profile": C.text_col("Аспекти"), "scorer": C.text_col("Рушій тональності")})
        if len(runs) > 1:
            with st.expander("Узгодженість моделей між запусками"):
                frames = {r: store.get_run_frame(r).set_index("review_id")["predicted"] for r in runs["run_id"]}
                lab = {r: L.model(m) + " · " + str(c)[:16] for r, m, c in zip(runs["run_id"], runs["model_name"], runs["created_at"])}
                agree = pd.DataFrame({lab[a]: {lab[b]: float((frames[a] == frames[b]).mean()) for b in frames} for a in frames})
                C.table(agree.reset_index(names="Запуск"))
    with st.expander("Керування даними"):
        d1, d2 = st.columns(2)
        if len(runs):
            rdel = d1.selectbox("Запуск для видалення", runs["run_id"], format_func=lambda r: run_options().get(r, r))
            if d1.button("Видалити запуск"):
                store.delete_run(rdel)
                st.success("Запуск видалено (відгуки збережено).")
                st.rerun()
        ok = d2.checkbox("Я розумію, що буде видалено набір і всі його запуски")
        if d2.button("Видалити набір даних", disabled=not ok):
            store.delete_dataset(dsid)
            st.success("Набір даних видалено.")
            st.rerun()
        m1, m2 = st.columns(2)
        if m1.button("Створити резервну копію бази"):
            st.success(f"Копію збережено: {store.backup()}")
        days = m2.number_input("Видалити запуски, старші за (днів)", 1, 3650, 365)
        if m2.button("Очистити старі запуски"):
            st.success(f"Видалено запусків: {store.purge_runs_older_than(int(days))}.")


def _open_run(rid: str) -> None:
    st.session_state["results_run"] = rid
    st.session_state["res_src"] = "mine"
    goto("results")


def page_results():
    C.header("Результати аналізу")
    opts = run_options()
    srcs = {"mine": "Мої аналізи", "demo": "Демо: 8 ігор Steam"}
    if "res_src" not in st.session_state:
        st.session_state["res_src"] = "mine" if opts else "demo"
    src = st.radio("Джерело", list(srcs), format_func=srcs.get, horizontal=True, key="res_src", label_visibility="collapsed")
    if src == "demo":
        return results_demo()
    if not opts:
        st.info("Ще немає жодного аналізу. Отримайте відгуки гри на сторінці «Завантаження відгуків» або перегляньте демо-результати.")
        st.button("Завантажити відгуки", type="primary", on_click=goto, args=("import",))
        return
    if st.session_state.get("results_run") not in opts:
        st.session_state["results_run"] = next(iter(opts))
    rid = st.selectbox("Аналіз", list(opts), format_func=opts.get, key="results_run")
    run = store.get_run(rid) or {}
    frame = store.get_run_frame(rid)
    meta = next((m for m in models_available if m["model_id"] == run.get("model_id")), None)
    classes = meta["classes"] if meta else sorted(set(frame["predicted"]) - {M.UNCERTAIN, M.UNSUPPORTED})
    ece = meta["metrics"].get("ece") if meta else None
    if meta and meta["dataset"].get("kind") == "synthetic_fixture":
        st.warning("Цей аналіз виконано моделлю, навченою на синтетичних даних: результати лише демонструють роботу інтерфейсу.")

    with st.expander("Фільтри"):
        f1, f2 = st.columns(2)
        sent = f1.multiselect("Прогноз", sorted(frame["predicted"].unique()), format_func=L.sentiment, placeholder="Оберіть…")
        dr = None
        if frame["published_at"].notna().any():
            lo, hi = frame["published_at"].min().date(), frame["published_at"].max().date()
            dr = f2.date_input("Період публікації", (lo, hi), min_value=lo, max_value=hi)
            dr = dr if isinstance(dr, tuple) and len(dr) == 2 else None
        else:
            f2.caption("У відгуках немає дат — фільтр за періодом недоступний.")
    f = filter_run_frame(frame, sentiments=sent or None, date_range=dr)
    if f.empty:
        st.warning("Жоден відгук не відповідає фільтрам.")
        return
    k = A.compute_kpis(f, classes, ece)
    asp_all = store.get_aspects(rid)
    asp = asp_all[asp_all["review_id"].isin(f["review_id"])]
    cards = [{"label": "Відгуків", "value": L.num(k["n_reviews"]), "sub": f"класифіковано {L.num(k['n_classified'])}"},
             {"label": "Позитивні", "value": L.pct(k.get("positive_share")), "accent": POS,
              "sub": f"{L.pct(k.get('positive_share_of_all'))} від усіх", "help": "Частка серед упевнено класифікованих відгуків."},
             {"label": "Негативні", "value": L.pct(k.get("negative_share")), "accent": NEG,
              "sub": f"{L.pct(k.get('negative_share_of_all'))} від усіх", "help": "Частка серед упевнено класифікованих відгуків."},
             {"label": "Невизначені", "value": L.pct(k["uncertain_share"]), "accent": UNC,
              "sub": f"непридатні: {L.num(k['n_unsupported'])}", "help": "Упевненість моделі нижча за поріг — прогноз не робиться."}]
    if k.get("supplied_labels"):
        sl = k["supplied_labels"]
        cards.append({"label": "Рекомендують у Steam", "value": L.pct(sl["positive_share"]), "accent": PRIMARY,
                      "sub": f"95 % ДІ {L.ci(*sl['positive_ci95'])}", "help": "Рішення авторів відгуків; не те саме, що тональність тексту."})
    C.kpis(cards)
    st.caption(f"Модель: {L.model(run.get('model_name', '—'))} · поріг невизначеності {L.num(run.get('threshold'), 2)} · "
               f"тональність аспектів: {L.scorer(run.get('scorer'))}")

    sec = C.sections({"over": "Огляд", "asp": "Аспекти", "rev": "Відгуки", "conc": "Висновок", "exp": "Експорт"}, "res_section")
    if sec == "over":
        c1, c2 = st.columns([1, 1.25])
        with c1:
            st.markdown("**Розподіл тональності**")
            counts = {c: int((f["predicted"] == c).sum()) for c in classes + [M.UNCERTAIN, M.UNSUPPORTED]}
            C.chart(CH.sentiment_distribution(counts))
        with c2:
            st.markdown("**Динаміка за датами публікації**")
            freq = st.radio("Період", list(FREQ), index=1, horizontal=True, format_func=FREQ.get, label_visibility="collapsed")
            t = A.trends(f, freq)
            if t is None:
                st.caption("Недостатньо дат публікації для побудови динаміки.")
            else:
                C.chart(CH.trend(t))
        if k["label_agreement"]:
            la = k["label_agreement"]
            st.caption(f"Збіг прогнозу з мітками набору: {L.pct(la['accuracy'])} на {L.reviews(la['n'])} (95 % ДІ {L.ci(*la['ci95'])}).")
    elif sec == "asp":
        aspects_tab(f, asp)
    elif sec == "rev":
        q1, q3, q2, q4, q5 = st.columns([2.6, 1.3, 1.2, 0.7, 0.8])
        query = q1.text_input("Пошук у тексті")
        use_rx = q1.checkbox("Регулярний вираз (наприклад, crash|bug)")
        sort_by = q3.selectbox("Сортування", ["published_at", "confidence", "votes_helpful", "playtime_hours"],
                               format_func={"published_at": "За датою", "confidence": "За впевненістю", "votes_helpful": "За корисністю",
                                            "playtime_hours": "За ігровим часом"}.get)
        desc = q2.selectbox("Порядок", [True, False], format_func={True: "За спаданням", False: "За зростанням"}.get,
                         help="За спаданням: спершу більші значення (для дати — найновіші)")
        page_size = q4.selectbox("Рядків", [10, 25, 50, 100], index=1)
        try:
            sf = search_text(f, query, regex=use_rx)
        except FilterError as exc:
            st.error(str(exc))
            sf = f
        sf = sf.sort_values(sort_by, ascending=not desc, na_position="last", kind="mergesort")
        pg = q5.number_input("Сторінка", 1, paginate(sf, 1, page_size)[1], 1)
        view, pages = paginate(sf, int(pg), page_size)
        st.caption(f"Знайдено {L.reviews(len(sf))} · сторінка {int(pg)} з {pages}")
        v = view[["text", "original_label", "predicted", "confidence", "published_at", "playtime_hours"]].copy()
        v["original_label"] = v["original_label"].map(lambda x: {"Positive": "Рекомендує", "Negative": "Не рекомендує"}.get(x, "—"))
        v["predicted"] = v["predicted"].map(L.sentiment)
        C.table(v, {"text": C.text_col("Відгук", width="large"), "original_label": C.text_col("Steam"), "predicted": C.text_col("Прогноз"),
                    "confidence": C.pct_col("Впевненість"), "published_at": st.column_config.DatetimeColumn("Дата", format="DD.MM.YYYY"),
                    "playtime_hours": C.num_col("Годин у грі", "%.1f")})
    elif sec == "conc":
        with st.expander("Пороги оцінки"):
            c = st.columns(4)
            cfg = A.RiskConfig(min_reviews=c[0].number_input("Мін. відгуків", 10, 100000, 100),
                               elevated_negative=c[1].slider("Підвищений рівень >", 0.05, 0.9, 0.30, 0.01),
                               watch_negative=c[2].slider("Увага >", 0.01, 0.9, 0.15, 0.01),
                               min_aspect_mentions=c[3].number_input("Мін. згадок аспекту", 5, 1000, 30))
        ass = A.assess(k, A.aspect_stats(asp, len(f), cfg.min_aspect_mentions), cfg)
        {"insufficient_evidence": st.warning, "elevated": st.error, "watch": st.warning, "no_elevated_indicator": st.success}[ass.level](f"**{ass.headline}**")
        for b in ass.basis:
            st.markdown("- " + b)
        st.markdown("**Рекомендації**")
        for i, r in enumerate(ass.recommendations, 1):
            st.markdown(f"{i}. {r}")
        for w in ass.warnings:
            st.caption(w)
    else:
        export_tab(rid, run, f, asp, meta, classes, k, sent)


def aspects_tab(f: pd.DataFrame, asp: pd.DataFrame) -> None:
    if asp.empty:
        st.info("У цьому аналізі немає згадок аспектів (або його виконано без аспектів).")
        return
    with st.expander("Налаштування"):
        min_n = st.slider("Мінімум відгуків зі згадкою для надійної оцінки", 5, 200, 30)
    stats = A.aspect_stats(asp, len(f), min_n)
    n_any = asp['review_id'].nunique()
    st.caption(f"Відгуків, що згадують хоча б один аспект: {L.num(n_any)} з {L.num(len(f))}. Кожна смуга — розподіл оцінок аспекту "
               f"серед відгуків, що його згадують; напівпрозорі смуги — аспекти, згадані менше ніж у {min_n} відгуках.")
    C.chart(CH.aspect_bars(stats))
    t = stats.assign(aspect=stats["aspect"].map(L.aspect), ci=[L.ci(a, b) for a, b in zip(stats["negative_ci_low"], stats["negative_ci_high"])],
                     reliable=stats["reliable"].map({True: "так", False: "ні"}))
    t["neutral_share"] = (1 - t["positive_share"] - t["negative_share"]).clip(lower=0)
    C.table(t[["aspect", "mentions", "coverage", "positive_share", "neutral_share", "negative_share", "ci", "mixed_share", "reliable"]],
            {"aspect": C.text_col("Аспект"), "mentions": C.num_col("Відгуків", help="Відгуки, що згадують аспект"),
             "coverage": C.bar_col("Охоплення", "Частка всіх відгуків, що згадують аспект"), "positive_share": C.pct_col("Позитивні"),
             "neutral_share": C.pct_col("Нейтральні"), "negative_share": C.pct_col("Негативні"), "ci": C.text_col("Негативні, 95 % ДІ"),
             "mixed_share": C.pct_col("з них змішані", "Відгуки, де аспект оцінено і позитивно, і негативно; вони вже враховані "
                                      "в колонках «Позитивні», «Нейтральні» або «Негативні» за середнім балом"),
             "reliable": C.text_col("Надійно", "«так», якщо згадок не менше порогу з «Налаштувань»")})
    pick = st.selectbox("Детальніше про аспект", list(stats["aspect"]), format_func=L.aspect)
    if int(stats.set_index("aspect").loc[pick, "mentions"]) < min_n:
        st.caption("Замало згадок, щоб робити висновки щодо цього аспекту.")
    e1, e2 = st.columns(2)
    for col, lab, title in ((e1, "Positive", "Позитивні фрагменти"), (e2, "Negative", "Негативні фрагменти")):
        col.markdown(f"**{title}**")
        ex = A.representative_excerpts(asp, f, pick, lab)
        for x in ex:
            col.markdown(f"> {x}")
        if not ex:
            col.caption("Немає.")
    if "matched" in asp.columns:
        with st.expander("Ключові слова, що визначили аспект"):
            kwc = asp[asp["aspect"] == pick]["matched"].dropna().str.split(", ").explode().value_counts().head(15)
            if len(kwc):
                st.caption(", ".join(f"{k} ({v})" for k, v in kwc.items()))
            ev = asp[asp["aspect"] == pick][["matched", "label", "compound", "snippet"]].head(40).assign(label=lambda d: d["label"].map(L.sentiment))
            C.table(ev, {"matched": C.text_col("Ключове слово"), "label": C.text_col("Оцінка"), "compound": C.num_col("Бал VADER", "%.2f"),
                         "snippet": C.text_col("Фрагмент тексту", width="large")})


def export_tab(rid, run, f, asp, meta, classes, k, sent) -> None:
    if meta is None:
        st.warning("Модель цього аналізу недоступна, тому звіт буде неповним.")
        return
    stats = A.aspect_stats(asp, len(f))
    ass = A.assess(k, stats)
    ds = store.get_dataset(run["dataset_id"])
    filters = {"прогноз": [L.sentiment(s) for s in sent] if sent else "усі"}
    exc = {r.aspect: A.representative_excerpts(asp, f, r.aspect, "Negative", 2) for r in A.top_aspects(stats, "criticized", 3).itertuples()}
    st.caption("Звіт містить параметри аналізу, показники тональності з довірчими інтервалами, аспекти, висновок та обмеження методики.")
    c1, c2, c3 = st.columns(3)
    if c1.button("Сформувати PDF-звіт", type="primary"):
        try:
            st.session_state["pdf"] = (rid, R.build_pdf(title="Звіт Media Sentiment Analytics", dataset=ds, run=run, model_meta=meta, filters=filters,
                                                         kpis=k, classes=classes, stats=stats, assessment=ass, excerpts=exc, trend_df=A.trends(f, "W")))
        except (OSError, ValueError, RuntimeError) as e:
            st.error(f"Не вдалося сформувати звіт: {e}")
    pdf = st.session_state.get("pdf")
    if pdf and pdf[0] == rid:
        c1.download_button("Завантажити PDF", pdf[1], f"report_{rid}.pdf", "application/pdf")
    c2.download_button("Результати (CSV)", R.export_csv(f, run, meta), f"results_{rid}.csv", "text/csv")
    c3.download_button("Зведення (JSON)", R.export_json(dataset=ds, run=run, model_meta=meta, kpis=k, stats=stats, assessment=ass, filters=filters),
                       f"summary_{rid}.json", "application/json")


def results_demo() -> None:
    over, long = result("e3_games_overview.csv"), result("e3_game_aspects.csv")
    if over is None or over.empty:
        st.info("Демо-результати відсутні. Запустіть `python scripts/run_experiments.py` або проаналізуйте власну гру.")
        return
    game = st.selectbox("Гра", list(over["game"]), key="demo_game")
    r = over.set_index("game").loc[game]
    C.kpis([{"label": "Відгуків", "value": L.num(r["reviews"]), "sub": "найновіші відгуки в Steam"},
            {"label": "Рекомендують у Steam", "value": L.pct(r["recommended_share"]), "accent": PRIMARY,
             "sub": f"95 % ДІ {L.ci(r['recommended_ci_low'], r['recommended_ci_high'])}"},
            {"label": "Позитивні (модель)", "value": L.pct(r["text_positive_share_of_classified"]), "accent": POS,
             "sub": "серед упевнено класифікованих",
             "help": "Модель, яка не бачила цю гру під час навчання. Навчена на збалансованих даних, тому частка нижча за рекомендації."},
            {"label": "Невизначені", "value": L.pct(r["text_uncertain_share"]), "accent": UNC},
            {"label": "Збіг з рекомендацією", "value": L.pct(r["text_vs_recommendation_agreement"]),
             "help": "Частка відгуків, де прогноз тексту збігся з рекомендацією автора."}])
    g = long[long["game"] == game] if long is not None else pd.DataFrame()
    if g.empty:
        st.info("Для цієї гри немає згадок аспектів.")
    else:
        st.markdown("**Оцінки аспектів**")
        with st.expander("Налаштування"):
            min_n = st.slider("Мінімум відгуків зі згадкою для надійної оцінки", 5, 100, 30, key="demo_min_n")
        g = g.assign(reliable=g["mentions"] >= min_n)
        st.caption("Напівпрозорі смуги — аспекти з малою кількістю згадок (оцінка ненадійна).")
        C.chart(CH.aspect_bars(g))
        t = g.assign(aspect=g["aspect"].map(L.aspect), ci=[L.ci(a, b) for a, b in zip(g["negative_ci_low"], g["negative_ci_high"])],
                     reliable=g["reliable"].map({True: "так", False: "ні"}))
        C.table(t[["aspect", "mentions", "coverage", "positive_share", "negative_share", "ci", "reliable"]],
                {"aspect": C.text_col("Аспект"), "mentions": C.num_col("Відгуків"), "coverage": C.bar_col("Охоплення"),
                 "positive_share": C.pct_col("Позитивні"), "negative_share": C.pct_col("Негативні"), "ci": C.text_col("Негативні, 95 % ДІ"),
                 "reliable": C.text_col("Надійно")})
    st.caption("Демо показує агреговані результати експерименту E3; тексти відгуків не публікуються.")


def render_comparison(over: pd.DataFrame, long: pd.DataFrame, min_n: int) -> None:
    cfg = {"game": C.text_col("Гра"), "reviews": C.num_col("Відгуків"), "recommended_share": C.bar_col("Рекомендують у Steam"),
           "text_positive_share_of_classified": C.bar_col("Позитивні (модель)", "Серед упевнено класифікованих відгуків"),
           "uncertain_share": C.pct_col("Невизначені"), "text_uncertain_share": C.pct_col("Невизначені"),
           "top_aspect": C.text_col("Найчастіший аспект"), "most_mentioned_aspect": C.text_col("Найчастіший аспект"),
           "most_negative_reliable_aspect": C.text_col("Найбільше критики")}
    t = over.copy()
    for col in ("top_aspect", "most_mentioned_aspect", "most_negative_reliable_aspect"):
        if col in t:
            t[col] = t[col].map(lambda a: L.aspect(a) if isinstance(a, str) else "—")
    C.table(t[[c for c in cfg if c in t.columns]], cfg)
    if "text_positive_share_of_classified" in over and over["text_positive_share_of_classified"].notna().any():
        st.markdown("**Рекомендації Steam і прогноз моделі**")
        C.chart(CH.recommend_vs_text(over))
        st.caption("Точка — частка, лінія — 95 % довірчий інтервал. Рекомендація автора і тональність тексту — різні речі.")
    if long is None or long.empty:
        st.info("Для обраних ігор немає згадок аспектів.")
        return
    st.markdown("**Гра × аспект**")
    hm = C.sections({"neg": "Частка негативних оцінок", "cov": "Охоплення"}, "cmp_heat")
    if hm == "neg":
        C.chart(CH.heatmap(long, "negative_share", f"Частка відгуків із негативною оцінкою аспекту («–» — менше {min_n} згадок)", min_n))
    else:
        C.chart(CH.heatmap(long.assign(mentions=long["mentions"].clip(lower=min_n)), "coverage",
                           "Частка відгуків гри, що згадують аспект", min_n, scheme="blues"))
    chi = X.chi2_between_games(long, min_n)
    if len(chi):
        with st.expander("Чи статистично значущі відмінності між іграми?"):
            st.caption("χ²-тест для кожного аспекту (ігри з достатньою кількістю згадок), поправка Гольма на множинні порівняння; "
                       "V Крамера — розмір ефекту (≈0,1 малий, 0,3 середній, 0,5 великий).")
            c = chi.assign(aspect=chi["aspect"].map(L.aspect), sig=chi["significant_0.05"].map({True: "так", False: "ні"}))
            C.table(c[["aspect", "games", "chi2", "p_holm", "cramers_v", "min_neg_share", "max_neg_share", "sig"]],
                    {"aspect": C.text_col("Аспект"), "games": C.num_col("Ігор"), "chi2": C.num_col("χ²", "%.2f"),
                     "p_holm": C.num_col("p (Гольм)", "%.4f"), "cramers_v": C.num_col("V Крамера", "%.2f"),
                     "min_neg_share": C.pct_col("Мін. частка негативу"), "max_neg_share": C.pct_col("Макс. частка негативу"),
                     "sig": C.text_col("Значуще (p < 0,05)")})
    st.caption("Автоматичний аналіз показує, що пишуть автори відгуків, а не об'єктивну якість гри.")


def page_compare():
    C.header("Порівняння ігор", "Тональність і аспекти кількох ігор поруч, з довірчими інтервалами та перевіркою значущості відмінностей.")
    srcs = {"demo": "Дослідницький корпус (8 ігор)", "mine": "Мої аналізи"}
    src = st.radio("Джерело", list(srcs), format_func=srcs.get, horizontal=True, key="cmp_src", label_visibility="collapsed")
    with st.expander("Налаштування"):
        min_n = st.slider("Мінімум відгуків зі згадкою для надійної оцінки аспекту", 5, 200, 30)
    if src == "demo":
        over, long = result("e3_games_overview.csv"), result("e3_game_aspects.csv")
        if over is None:
            st.info("Результати дослідження відсутні. Запустіть `python scripts/run_experiments.py` або оберіть «Мої аналізи».")
            return
        render_comparison(over, long, min_n)
        mon = result("e3_monthly.csv")
        if mon is not None and len(mon) and mon["month"].nunique() >= 2:
            with st.expander("Кількість відгуків за місяцями"):
                C.chart(CH.monthly(mon))
        return
    opts = {r: v for r, v in run_options().items()}
    runs = store.list_runs()
    opts = {r: v for r, v in opts.items() if r in set(runs[runs["aspect_profile"] != "none"]["run_id"])}
    if len(opts) < 2:
        st.info("Потрібно щонайменше два аналізи з аспектами (по одному на гру). Отримайте відгуки кількох ігор на сторінці «Завантаження відгуків».")
        return
    pick = st.multiselect("Аналізи для порівняння (2–6)", list(opts), format_func=opts.get, max_selections=6, key="cmp_runs", placeholder="Оберіть…")
    if len(pick) < 2:
        st.caption("Оберіть щонайменше два аналізи.")
        return
    sums = []
    for rid in pick:
        run = store.get_run(rid) or {}
        meta = next((m for m in models_available if m["model_id"] == run.get("model_id")), None)
        classes = meta["classes"] if meta else ["Negative", "Positive"]
        sums.append(A.game_summary(store.get_run_frame(rid), store.get_aspects(rid), classes, name=opts[rid].split(" · ")[0],
                                   min_mentions=min_n, ece=(meta or {}).get("metrics", {}).get("ece")))
    names = [s_["game"] for s_ in sums]
    if len(set(names)) < len(names):
        for i, s_ in enumerate(sums):
            s_["game"] = f"{s_['game']} ({i + 1})"
    over, _, _ = A.comparison_tables(sums)
    over = over.rename(columns={"text_positive_share": "text_positive_share_of_classified"})
    for i, s_ in enumerate(sums):
        lo, hi = s_["kpis"].get("positive_share_ci95", (np.nan, np.nan))
        over.loc[i, "text_positive_ci_low"], over.loc[i, "text_positive_ci_high"] = lo, hi
    if over["recommended_share"].isna().all():
        over = over.drop(columns=[c for c in over.columns if c.startswith("recommended")])
    long = pd.concat([s_["aspects"].assign(game=s_["game"]) for s_ in sums if len(s_["aspects"])], ignore_index=True) \
        if any(len(s_["aspects"]) for s_ in sums) else pd.DataFrame()
    render_comparison(over, long, min_n)
    if len(long):
        st.download_button("Завантажити порівняння (CSV)", long.to_csv(index=False).encode("utf-8-sig"), "game_comparison.csv", "text/csv")


def page_single():
    C.header("Перевірка відгуку", "Введіть англомовний відгук — система визначить тональність, оцінить окремі аспекти гри та пояснить рішення.")
    if not need_model():
        return
    pred = get_predictor(active_id, thr_override)
    if "single_text" not in st.session_state:
        st.session_state["single_text"] = ""
    cols = st.columns(len(SAMPLES))
    for col, (lab, txt) in zip(cols, SAMPLES.items()):
        prof = "Movies / TV" if "фільм" in lab else "Video games"
        col.button(lab, key=f"smp_{lab}", on_click=lambda t=txt, p=prof: st.session_state.update(single_text=t, single_profile=p),
                   width="stretch")
    text = st.text_area("Текст відгуку (англійською)", key="single_text", height=120)
    c1, c2 = st.columns([1, 3])
    if st.session_state.get("single_profile") not in PROFILES:
        st.session_state["single_profile"] = list(PROFILES)[0]
    profile_name = c2.selectbox("Профіль аспектів", list(PROFILES), format_func=lambda x: L.PROFILES.get(x, x), label_visibility="collapsed",
                                key="single_profile")
    if not c1.button("Аналізувати", type="primary", width="stretch"):
        return
    if not text.strip():
        st.warning("Введіть текст відгуку.")
        return
    res = pred.predict([text]).iloc[0]
    left, right = st.columns([1, 1.3])
    with left:
        if res["label"] == M.UNSUPPORTED:
            st.error(f"Прогноз неможливий: {L.STATUS.get(res['status'], res['status_message'])}")
        else:
            lab = res["label"]
            msg = (f"**{L.sentiment(lab)}** — впевненість {L.pct(res['confidence'])}" if lab != M.UNCERTAIN else
                   f"**Невизначено** — максимальна ймовірність {L.pct(res['confidence'])} нижча за поріг {pred.meta.get('abstain_threshold'):.2f}")
            {"Positive": st.success, "Negative": st.error, M.UNCERTAIN: st.warning}.get(lab, st.info)(msg)
            C.chart(CH.probabilities({c: res[f"p_{c.lower()}"] for c in pred.classes}))
            ece = pred.meta["metrics"].get("ece")
            st.caption(f"{L.model(pred.name)} · двокласова модель (без нейтрального класу)"
                       + (f" · похибка калібрування ECE {L.num(ece, 3)} (ця модель, один запуск; у E1 — середнє за 3 запусками)"
                          if ece is not None else ""))
    with right:
        st.markdown("**Аспекти**")
        ar = analyse_aspects(text, PROFILES[profile_name], get_scorer()).by_aspect()
        if not ar:
            st.caption("Жоден аспект у тексті не згадується.")
        else:
            t = pd.DataFrame([{"aspect": L.aspect(a), "label": L.sentiment(v["label"]) + (" (змішана)" if v["mixed"] else ""),
                               "score": v["compound"], "kw": v["matched"], "ev": " | ".join(v["snippets"])} for a, v in ar.items()])
            C.table(t, {"aspect": C.text_col("Аспект"), "label": C.text_col("Оцінка"), "score": C.num_col("Бал", "%.2f"),
                        "kw": C.text_col("Ключові слова"), "ev": C.text_col("Фрагмент", width="large")})
    if res["label"] != M.UNSUPPORTED:
        with st.expander("Чому модель так вирішила?"):
            ex = explain_local(pred.pipe, text)
            st.caption(f"Метод: {ex['method']}")
            e1, e2 = st.columns(2)
            cfg = {"feature": C.text_col("Слово / фраза"), "contribution": C.num_col("Внесок", "%.4f")}
            e1.markdown("**На користь прогнозу**")
            with e1:
                C.table(pd.DataFrame(ex["supporting"], columns=["feature", "contribution"]), cfg)
            e2.markdown("**Проти прогнозу**")
            with e2:
                C.table(pd.DataFrame(ex["opposing"], columns=["feature", "contribution"]), cfg)
            for n_ in ex["notes"]:
                st.caption(n_)


def zip_results() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(settings.results_dir.glob("*")):
            if p.suffix in (".csv", ".json", ".png"):
                z.write(p, p.name)
    return buf.getvalue()


SUMMARY_COLS = {"model": C.text_col("Модель"), "split": C.text_col("Схема оцінювання"), "runs": C.num_col("Запусків"),
                "macro_f1_mean": C.num_col("Macro-F1", "%.3f"), "macro_f1_std": C.num_col("± ст. відх.", "%.3f"),
                "balanced_accuracy_mean": C.num_col("Balanced accuracy", "%.3f"), "f1_neg_mean": C.num_col("F1 (негативні)", "%.3f"),
                "roc_auc_mean": C.num_col("ROC-AUC", "%.3f"), "ece_mean": C.num_col("ECE", "%.3f", "Похибка калібрування ймовірностей"),
                "train_seconds_mean": C.num_col("Навчання, с", "%.2f"), "inference_ms_per_1000_mean": C.num_col("мс / 1000 відгуків", "%.0f"),
                "model_size_kb_mean": C.num_col("Розмір, КБ", "%.0f")}


def page_experiments():
    man = result_manifest()
    C.header("Експерименти", "Перевірка якості системи на реальних відгуках Steam: порівняння моделей (E1), виявлення аспектів (E2) і порівняння ігор (E3).")
    if man:
        env = man.get("environment", {})
        c1, c2 = st.columns([3, 1.2], vertical_alignment="center")
        c1.caption(f"Обчислено {str(man.get('created_at', '?'))[:10]} · Python {env.get('python')} · scikit-learn {env.get('sklearn')} · "
                   f"vaderSentiment {env.get('vaderSentiment') or '—'}")
        c2.download_button("Усі таблиці та графіки (ZIP)", zip_results(), "msa_results.zip", "application/zip", width="stretch")
    else:
        st.info("Результатів експериментів ще немає. Відтворити: `python scripts/collect_steam_corpus.py`, потім `python scripts/run_experiments.py`.")
    sec = C.sections({"data": "Дані", "e1": "E1 · Моделі", "e2": "E2 · Аспекти", "e3": "E3 · Ігри", "method": "Методика",
                      "rerun": "Повторити на своїх даних"}, "exp_section")
    {"data": lambda: exp_data(man), "e1": lambda: exp_e1(man), "e2": lambda: exp_e2(man), "e3": exp_e3,
     "method": exp_method, "rerun": exp_rerun}[sec]()


def exp_data(man: dict) -> None:
    c = man.get("corpus")
    if not c:
        st.caption("Корпус не зібрано.")
        return
    st_ = result("corpus_stats.csv")
    period = "–"
    if st_ is not None and "date_min" in st_:
        tot = st_[st_["game"] == "TOTAL"]
        if len(tot):
            period = f"{tot.iloc[0]['date_min']} — {tot.iloc[0]['date_max']}"
    C.kpis([{"label": "Зібрано відгуків", "value": L.num(c.get("raw_rows")), "sub": f"Steam API, {str(c.get('collected_at'))[:10]}"},
            {"label": "Після очищення", "value": L.num(c.get("kept_rows")), "sub": f"мін. {c.get('min_words')} слів, англійською"},
            {"label": "Ігор", "value": len(c.get("games", []))}, {"label": "Період відгуків", "value": _dmy(period.split(" — ")[-1]) if period != "–" else "–",
                                                                  "sub": f"з {_dmy(period.split(' — ')[0])}" if period != "–" else None}])
    ex = result("corpus_exclusions.csv")
    if ex is not None:
        st.markdown("**Виключені записи за кроками обробки**")
        C.table(ex.assign(game=ex["game"].replace({"TOTAL": "Разом"})).rename(columns=L.EXCLUSION))
    if st_ is not None:
        st.markdown("**Склад корпусу**")
        C.table(st_.assign(game=st_["game"].replace({"TOTAL": "Разом"}))[["game", "reviews", "recommended_share", "natural_sample",
                                                                          "natural_recommended_share", "words_median"]],
                {"game": C.text_col("Гра"), "reviews": C.num_col("Відгуків"), "recommended_share": C.pct_col("«Рекомендую» (корпус)"),
                 "natural_sample": C.num_col("Природна вибірка"), "natural_recommended_share": C.pct_col("«Рекомендую» (природна)"),
                 "words_median": C.num_col("Медіана слів")})
        st.caption("Корпус = природна вибірка (найновіші відгуки) + збалансована (порівну рекомендованих і нерекомендованих). "
                   "Тексти відгуків зберігаються лише на комп'ютері автора.")


def exp_e1(man: dict) -> None:
    e1 = result("e1_summary.csv")
    if e1 is None or e1.empty:
        st.caption("E1 ще не виконано.")
        return
    st.caption("Задача: за текстом передбачити рекомендацію автора в Steam (`voted_up`). Це не те саме, що тональність тексту.")
    real = e1[e1["model"] != "Majority baseline"]
    best_r = real[real["split"] == "random"].sort_values("macro_f1_mean", ascending=False).iloc[0]
    best_l = real[real["split"] == "logo"].sort_values("macro_f1_mean", ascending=False).iloc[0]
    base = e1[e1["model"] == "Majority baseline"]["macro_f1_mean"].mean()
    C.kpis([{"label": "Найкраще: випадковий поділ", "value": L.num(best_r["macro_f1_mean"], 3), "sub": f"macro-F1, {L.model(best_r['model'])}"},
            {"label": "Найкраще: нова гра", "value": L.num(best_l["macro_f1_mean"], 3), "sub": f"macro-F1, {L.model(best_l['model'])}",
             "help": "Навчання на 7 іграх, тест на 8-й (leave-one-game-out)."},
            {"label": "Базова лінія", "value": L.num(base, 3), "sub": "завжди найчастіший клас"}])
    metric = st.radio("Метрика", ["macro_f1", "balanced_accuracy"], horizontal=True,
                      format_func={"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy"}.get, label_visibility="collapsed")
    C.chart(CH.model_comparison(e1, metric, "Macro-F1" if metric == "macro_f1" else "Balanced accuracy"))
    t = e1.assign(model=e1["model"].map(L.model), split=e1["split"].map(L.SPLIT))
    C.table(t[[c for c in SUMMARY_COLS if c in t.columns]], SUMMARY_COLS)
    c1, c2 = st.columns(2)
    with c1:
        pg = result("e1_random_vs_logo_per_game.csv")
        if pg is not None and len(pg):
            st.markdown("**Macro-F1 за іграми (Linear SVM)**")
            C.chart(CH.per_game_shift(pg[pg["model"] == "svm_cal"]))
    with c2:
        runs = result("e1_random_runs.csv")
        if runs is not None and "cm" in runs:
            first = runs[runs["seed"] == runs["seed"].min()]
            kinds = [k for k in ["svm_cal", "logreg", "nb", "rf", "majority"] if k in set(first["kind"])]
            kind = st.selectbox("Матриця помилок", kinds, format_func=lambda k: L.MODEL_SHORT.get(k, k))
            row = first[first["kind"] == kind].iloc[0]
            C.chart(CH.confusion(json.loads(row["cm"]), ["Negative", "Positive"], f"Випадковий поділ, seed {int(row['seed'])}"))


def exp_e2(man: dict) -> None:
    e2 = result("e2_summary.csv")
    if e2 is None or e2.empty:
        st.caption("E2 ще не виконано.")
        return
    src = (man.get("e2", {}).get("config", {}) or {}).get("source", X.BENCH_SOURCE)
    st.caption(f"Еталон: [{src['name']}]({src['url']}) — 900 + 200 англомовних відгуків Steam, ліцензія {src['license']}, "
               "розмічено наявність аспектів (без тональності). Оцінюється лише виявлення аспектів.")
    test = e2[e2["evaluated_on"].str.startswith("test")]
    cards = []
    for _, r in test.iterrows():
        nm = r["method"].replace("Dictionary", "Словник").replace("TF-IDF + LogReg", "Навчена модель").split(" (")[0]
        cards.append({"label": nm, "value": L.num(r["macro_f1"], 3), "sub": f"macro-F1, 95 % ДІ {L.num(r['macro_f1_ci_low'], 3)}–{L.num(r['macro_f1_ci_high'], 3)}",
                      "accent": PRIMARY if "v2" in r["method"] else None})
    C.kpis(cards)
    per = result("e2_per_aspect.csv")
    if per is not None and len(per):
        C.chart(CH.aspect_f1(per))
    t = e2.assign(method=e2["method"].map(L.method_e2),
                  evaluated_on=e2["evaluated_on"].str.replace("supplementary", "додатково", regex=False))
    C.table(t[["method", "evaluated_on", "macro_precision", "macro_recall", "macro_f1", "micro_f1"]],
            {"method": C.text_col("Метод"), "evaluated_on": C.text_col("Оцінено на"), "macro_precision": C.num_col("Macro-Precision", "%.3f"),
             "macro_recall": C.num_col("Macro-Recall", "%.3f"), "macro_f1": C.num_col("Macro-F1", "%.3f"), "micro_f1": C.num_col("Micro-F1", "%.3f")})
    st.caption("Відповідність аспектів: Story ← Сюжет; Gameplay ← Геймплей + Керування; Visual ← Графіка; Audio ← Звук; "
               "Technical ← Продуктивність + Баги; Price ← Ціна. Мультиплеєр і Контент у еталоні відсутні.")
    kw = result("e2_keyword_errors.csv")
    if kw is not None and len(kw):
        with st.expander("Аналіз помилок: ключові слова з хибними спрацюваннями"):
            methods = list(dict.fromkeys(kw["method"]))
            m = st.selectbox("Метод", methods, format_func=lambda x: x.replace("Dictionary", "Словник"), key="e2kw")
            d = kw[kw["method"] == m].head(25).assign(aspect=lambda x: x["aspect"].map(L.aspect))
            C.table(d[["aspect", "keyword", "fp_reviews", "tp_reviews", "precision"]],
                    {"aspect": C.text_col("Аспект"), "keyword": C.text_col("Ключ"), "fp_reviews": C.num_col("Хибні"),
                     "tp_reviews": C.num_col("Правильні"), "precision": C.pct_col("Точність ключа")})
    ex = result("e2_error_examples.csv")
    if ex is not None and len(ex):
        with st.expander("Приклади помилок"):
            d = ex.assign(aspect=ex["aspect"].map(L.aspect), error=ex["error"].map({"false_positive": "хибне спрацювання",
                                                                                     "false_negative": "пропуск"}),
                          method=ex["method"].map(L.method_e2))
            C.table(d[["method", "aspect", "error", "trigger", "excerpt"]],
                    {"method": C.text_col("Метод"), "aspect": C.text_col("Аспект"), "error": C.text_col("Помилка"),
                     "trigger": C.text_col("Ключ"), "excerpt": C.text_col("Фрагмент (CC BY 4.0)", width="large")})


def exp_e3() -> None:
    over = result("e3_games_overview.csv")
    if over is None or over.empty:
        st.caption("E3 ще не виконано.")
        return
    chi = result("e3_chi2_tests.csv")
    if chi is not None and len(chi) and "p_value" in chi:
        sig = chi[chi["significant_0.05"]]["aspect"].map(L.aspect).tolist()
        st.markdown(f"Статистично значущі відмінності між іграми (χ², поправка Гольма): **{', '.join(sig) if sig else 'не виявлено'}**.")
    C.chart(CH.recommend_vs_text(over))
    st.button("Відкрити інтерактивне порівняння ігор", on_click=_open, args=("compare",))


def exp_method() -> None:
    st.markdown("""
| Компонент | Стан |
|---|---|
| Отримання відгуків Steam, імпорт CSV / JSON | реалізовано, перевірено |
| Класифікатори TF-IDF: Logistic Regression, Naive Bayes, Random Forest, Linear SVM | реалізовано, E1 |
| Невизначеність прогнозу (поріг з валідаційної вибірки), калібрування (ECE) | реалізовано |
| Виявлення аспектів (словник v2) | реалізовано, E2 |
| Тональність аспектів (VADER + ігрові терміни) | реалізовано, кількісно перевіряється лише ручною розміткою |
| Порівняння ігор з довірчими інтервалами та χ² | реалізовано, E3 |
| Трансформери, нейромережевий ABSA, інші мови | подальші дослідження |
""")
    with st.expander("Формули показників"):
        st.markdown("""
- **Позитивні (з класифікованих)** = позитивні / упевнено класифіковані (без «Невизначено» та «Не підтримується»).
- **Позитивні (від усіх)** = позитивні / усі відгуки; разом із негативними, невизначеними та непридатними дає 100 %.
- **Охоплення аспекту** = відгуки зі згадкою аспекту / усі відгуки.
- **Частка негативу аспекту** = відгуки з негативною оцінкою аспекту / відгуки зі згадкою (одна оцінка на відгук).
- **Довірчі інтервали** — інтервал Вільсона, 95 %. Аспект вважається надійним від 30 згадок.
""")
    sc = scorer_status()
    st.caption(f"Тональність аспектів: {sc['name']}. {sc['note']} Моделі працюють з англійськими відгуками.")


def exp_rerun() -> None:
    st.caption("Повторює E1 (випадковий поділ vs нова гра) на ваших наборах даних: кожен набір — окрема гра; потрібні мітки рекомендацій.")
    ds = store.list_datasets()
    cand = []
    for _, r in ds.iterrows():
        smy = store.get_dataset(r["dataset_id"])["summary"]
        if len(smy.get("label_distribution", {})) >= 2 and smy.get("labeled_rows", 0) >= 40:
            cand.append(r["dataset_id"])
    if len(cand) < 2:
        st.info("Потрібно щонайменше два розмічені набори (≥ 40 відгуків з мітками, обидва класи).")
        return
    names = ds.set_index("dataset_id")
    sel = st.multiselect("Набори даних (ігри)", cand, default=cand[:6], format_func=lambda d: names.loc[d, "product_name"] or names.loc[d, "name"],
                         max_selections=8, placeholder="Оберіть…")
    kinds = st.multiselect("Моделі", list(M.MODEL_KINDS), default=["logreg", "nb", "svm_cal"], format_func=lambda k: L.MODEL_SHORT.get(k, k), placeholder="Оберіть…")
    seed = st.number_input("Seed", 0, 10_000, settings.random_state)
    if st.button("Запустити E1", type="primary") and len(sel) >= 2 and kinds:
        parts = [store.get_reviews(d).assign(game=names.loc[d, "product_name"] or names.loc[d, "name"]) for d in sel]
        try:
            prep = X.prepare_corpus(pd.concat(parts, ignore_index=True), require_english=False)
            with st.spinner("Навчання та оцінювання…"):
                r = X.run_e1(prep.df, seeds=(int(seed),), kinds=kinds, keep_models_seed=None)
        except ValueError as exc:
            st.error(f"Не вдалося виконати експеримент: {exc}")
            return
        eid = store.save_experiment(f"E1 in-app seed={seed}", {"datasets": sel, "models": kinds, "seed": int(seed), **r["config"]},
                                    {"summary": r["summary"].to_dict("records")})
        st.session_state["e1_inapp"] = {"summary": r["summary"], "excl": prep.exclusions, "eid": eid}
    res = st.session_state.get("e1_inapp")
    if res:
        st.success("Експеримент виконано та збережено.")
        C.chart(CH.model_comparison(res["summary"]))
        t = res["summary"].assign(model=res["summary"]["model"].map(L.model), split=res["summary"]["split"].map(L.SPLIT))
        C.table(t[[c for c in SUMMARY_COLS if c in t.columns]], SUMMARY_COLS)
        with st.expander("Виключені записи"):
            C.table(res["excl"].rename(columns=L.EXCLUSION))
        st.download_button("Завантажити (CSV)", res["summary"].to_csv(index=False).encode("utf-8-sig"), "e1_inapp_summary.csv", "text/csv")


def page_models():
    C.header("Навчання моделей", "Навчіть і порівняйте класифікатори на власному розміченому наборі даних.")
    ds = store.list_datasets()
    labeled = []
    for _, r in ds.iterrows():
        sm = store.get_dataset(r["dataset_id"])["summary"]
        if sm.get("labeled_rows", 0) >= 60 and len(sm.get("label_distribution", {})) >= 2:
            labeled.append(r["dataset_id"])
    if not labeled:
        st.info("Немає придатного розміченого набору (потрібно ≥ 60 відгуків з мітками двох класів). Завантажте його на сторінці «Завантаження відгуків».")
    else:
        names = ds.set_index("dataset_id")["name"].to_dict()
        c = st.columns([3, 1, 1, 1])
        dsid = c[0].selectbox("Розмічений набір", labeled, format_func=names.get)
        seed = c[1].number_input("Seed", 0, 10_000, settings.random_state)
        test_size = c[2].slider("Тестова частка", 0.1, 0.4, 0.15, 0.05)
        cv = c[3].selectbox("Фолди CV", [0, 3, 5], index=1, help="Крос-валідація лише на навчальній частині.")
        kinds = st.multiselect("Моделі", list(M.MODEL_KINDS), default=list(M.MODEL_KINDS), format_func=lambda k: L.MODEL_SHORT.get(k, k), placeholder="Оберіть…")
        info = store.get_dataset(dsid)
        if info["source"] == "steam_api":
            st.caption("Мітки Steam — рекомендації авторів, тому метрики показують узгодженість тексту з рекомендацією.")
        if st.button("Навчити та оцінити", type="primary") and kinds:
            rev = store.get_reviews(dsid)
            try:
                tr, va, te, rep = D.make_splits(rev, val_size=0.15, test_size=test_size, seed=int(seed))
            except D.DatasetError as exc:
                st.error(str(exc))
                tr = None
            if tr is not None:
                dinfo = {"kind": "real", "dataset_id": dsid, "name": info["name"], "source": info["source"], "fingerprint": info["fingerprint"], "split": rep}
                prog, results = st.progress(0.0), []
                for i, kd in enumerate(kinds):
                    results.append(M.train_and_evaluate(kd, tr, va, te, dataset_info=dinfo, cv_folds=int(cv), seed=int(seed)))
                    prog.progress((i + 1) / len(kinds), f"Навчено: {L.MODEL_SHORT.get(kd, kd)}")
                prog.empty()
                eid = store.save_experiment(f"{info['name']} seed={seed}", {"dataset": dinfo, "kinds": kinds, "seed": int(seed), "test_size": test_size},
                                            {m["model_id"]: m["metrics"] for m in results})
                st.session_state["bench"] = {"results": results, "split": rep, "eid": eid}
                st.success("Моделі навчено й збережено. Щоб обрати їх, увімкніть «Показати власні моделі» в боковій панелі.")
    b = st.session_state.get("bench")
    if b:
        rep = b["split"]
        st.caption(f"Навчальна {L.num(rep['n_train'])} · валідаційна {L.num(rep['n_val'])} · тестова {L.num(rep['n_test'])} відгуків · "
                   f"майже-дублікати тест↔навчання: {rep.get('near_duplicates_test_vs_train', '—')} · seed {rep['seed']}")
        rows = []
        for m in b["results"]:
            x = m["metrics"]
            rows.append({"model": L.model(m["name"]), "accuracy": x["accuracy"], "ci": f"{L.num(x['accuracy_ci95'][0], 3)}–{L.num(x['accuracy_ci95'][1], 3)}",
                         "macro_f1": x["macro_f1"], "balanced": x["balanced_accuracy"], "auc": x.get("roc_auc"), "ece": x.get("ece"),
                         "cv": (m["cross_validation"] or {}).get("macro_f1_mean"), "train": x["train_seconds"],
                         "infer": x["inference_ms_per_1000"], "kb": round(x["model_size_bytes"] / 1024)})
        tbl = pd.DataFrame(rows)
        C.table(tbl, {"model": C.text_col("Модель"), "accuracy": C.num_col("Accuracy", "%.3f"), "ci": C.text_col("Accuracy, 95 % ДІ"),
                      "macro_f1": C.num_col("Macro-F1", "%.3f"), "balanced": C.num_col("Balanced acc.", "%.3f"), "auc": C.num_col("ROC-AUC", "%.3f"),
                      "ece": C.num_col("ECE", "%.3f"), "cv": C.num_col("CV macro-F1", "%.3f"), "train": C.num_col("Навчання, с", "%.2f"),
                      "infer": C.num_col("мс / 1000", "%.0f"), "kb": C.num_col("КБ")})
        d1, d2 = st.columns(2)
        d1.download_button("Результати (CSV)", tbl.to_csv(index=False).encode("utf-8-sig"), "benchmark_results.csv", "text/csv")
        d2.download_button("Повні результати (JSON)", json.dumps({"split": rep, "models": b["results"]}, indent=2, default=str).encode("utf-8"),
                           "benchmark_results.json", "application/json")
        insp = st.selectbox("Матриця помилок", [m["model_id"] for m in b["results"]],
                            format_func=lambda i: L.model(next(m["name"] for m in b["results"] if m["model_id"] == i)))
        mm = next(m for m in b["results"] if m["model_id"] == insp)["metrics"]
        C.chart(CH.confusion(mm["confusion_matrix"], mm["classes"], "Тестова вибірка"))
    with st.expander("Збережені моделі"):
        ms = M.list_models()
        if ms:
            C.table(pd.DataFrame([{"Модель": model_label(m), "Accuracy": m["metrics"].get("accuracy"),
                                   "Macro-F1": m["metrics"].get("macro_f1"),
                                   "Походження": "демо-набір" if m.get("_origin") == "demo" else "навчена тут"} for m in ms]),
                    {"Accuracy": C.num_col("Accuracy", "%.3f"), "Macro-F1": C.num_col("Macro-F1", "%.3f")})
            st.caption("Показники кожної збереженої моделі — один запуск на її тестовій вибірці. Порівняння моделей для вибору методу — "
                       "у «Експерименти» → «E1 · Моделі» (середнє за кількома запусками та перевірка на нових іграх).")
            own_ms = [m for m in ms if m.get("_origin") != "demo"]
            if own_ms:
                d1_, d2_ = st.columns([3, 1], vertical_alignment="bottom")
                del_id = d1_.selectbox("Видалити власну модель", [m["model_id"] for m in own_ms], format_func=lambda i: model_labels.get(i, i),
                                       key="del_model")
                if d2_.button("Видалити модель", key="del_model_btn"):
                    M.delete_model(del_id)
                    st.cache_resource.clear()
                    st.rerun()
        st.caption(f"Збережено експериментів: {len(store.list_experiments())}")
    with st.expander("Демонстраційна модель на синтетичних даних"):
        st.caption("Лише для перевірки інтерфейсу: синтетичні тексти тривіально розділяються, метрики нічого не кажуть про реальну якість.")
        if st.button("Навчити демонстраційну модель"):
            df = synthetic_reviews(200)
            tr, va, te, rep = D.make_splits(df)
            M.train_and_evaluate("logreg", tr, va, te, dataset_info={"kind": "synthetic_fixture", "name": "synthetic development fixture", "split": rep}, cv_folds=0)
            st.success("Модель створено — її можна обрати в боковій панелі.")


def page_annotation():
    C.header("Ручна розмітка", "Невелика вибірка для незалежної перевірки: чи збігається рекомендація Steam і прогноз моделі з тональністю тексту.")
    st.caption(N.LIMITATION_UK)
    ds = store.list_datasets()
    if ds.empty:
        st.info("Спочатку завантажте набір даних.")
        return
    names = ds.set_index("dataset_id")["name"].to_dict()
    dsid = st.selectbox("Набір даних", ds["dataset_id"], format_func=names.get, key="ann_ds")
    reviews = store.get_reviews(dsid)
    c = st.columns(3)
    annotator = c[0].text_input("Анотатор", "annotator1")
    n = c[1].number_input("Розмір вибірки", 10, 300, 120, 10, help="100–150 відгуків дають похибку близько ±8–9 п.п.")
    seed = c[2].number_input("Seed вибірки", 0, 10_000, 42)
    sample = N.draw_sample(reviews, int(n), int(seed))
    ann = store.get_annotations(dsid)
    mine = ann[ann["annotator"] == annotator] if len(ann) else ann
    done = set(mine["review_id"].astype(str)) if len(mine) else set()
    todo = [r for r in sample if r not in done]
    n_done = len(done & set(sample))
    st.progress(min(1.0, n_done / max(len(sample), 1)), f"Розмічено {n_done} з {len(sample)}")
    aspects = list(PROFILES["Video games"])
    if todo:
        rid = todo[0]
        row = reviews[reviews["review_id"].astype(str) == rid].iloc[0]
        with st.container(border=True):
            st.markdown(str(row["text"])[:4000])
        st.caption("Прогнози системи приховано, щоб не впливати на оцінку.")
        overall = st.radio("Тональність тексту", N.OVERALL, horizontal=True, key=f"ov_{rid}", format_func=L.OVERALL.get, index=None)
        mentioned = st.multiselect("Про які аспекти пише автор?", aspects, key=f"asp_{rid}", format_func=L.aspect, placeholder="Оберіть…")
        asp_lab = {a: st.selectbox(f"Оцінка: {L.aspect(a)}", N.ASPECT_SENTIMENTS, key=f"as_{rid}_{a}", format_func=L.sentiment) for a in mentioned}
        note = st.text_input("Примітка", "", key=f"note_{rid}")
        b1, b2, _ = st.columns([1.3, 1.6, 3])
        if b1.button("Зберегти й далі", type="primary"):
            if overall is None:
                st.warning("Оберіть тональність тексту.")
            else:
                store.save_annotation(dsid, rid, annotator, overall, asp_lab, note)
                st.rerun()
        if b2.button("Пропустити", help="Не відгук або текст нечитабельний"):
            store.save_annotation(dsid, rid, annotator, "Unclear", {}, "skipped")
            st.rerun()
    else:
        st.success("Вибірку повністю розмічено.")
    if len(mine):
        st.subheader("Порівняння з розміткою")
        runs = store.list_runs(dsid)
        frame = asp = None
        if len(runs):
            opts = run_options()
            rid_run = st.selectbox("Аналіз для оцінювання", list(runs["run_id"]), format_func=lambda r: opts.get(r, r), key="ann_run")
            frame, asp = store.get_run_frame(rid_run), store.get_aspects(rid_run)
        ev = N.evaluate(mine, reviews, frame, asp, aspects)
        cards = [{"label": "Розмічено", "value": L.num(ev["n"])}]
        for key_, title in (("supplied_vs_manual", "Steam ↔ розмітка"), ("model_vs_manual", "Модель ↔ розмітка")):
            r = ev.get(key_)
            if r:
                cards.append({"label": title, "value": L.pct(r["agreement"]), "sub": f"κ Коена {L.num(r['cohen_kappa'], 2)}, n = {r['n']}",
                              "help": f"95 % ДІ {L.ci(*r['ci95'])}. Лише відгуки з позитивною чи негативною розміткою."})
        C.kpis(cards)
        cross = pd.DataFrame(ev["manual_by_supplied_label"]).fillna(0).astype(int)
        cross.index = [{"Positive": "Steam: рекомендує", "Negative": "Steam: не рекомендує"}.get(i, i) for i in cross.index]
        cross.columns = [L.OVERALL.get(c, c) for c in cross.columns]
        st.markdown("**Розмітка тексту залежно від рекомендації Steam**")
        C.table(cross.reset_index(names=""))
        if "aspects" in ev:
            st.markdown("**Аспекти: система ↔ розмітка**")
            a = ev["aspects"].assign(aspect=ev["aspects"]["aspect"].map(L.aspect))
            C.table(a, {"aspect": C.text_col("Аспект"), "manual_mentions": C.num_col("Згадок (розмітка)"), "system_mentions": C.num_col("Згадок (система)"),
                        "tp": C.num_col("Збіги"), "precision": C.num_col("Precision", "%.2f"), "recall": C.num_col("Recall", "%.2f"),
                        "f1": C.num_col("F1", "%.2f"), "sentiment_pairs": C.num_col("Пар для тональності"),
                        "sentiment_accuracy": C.num_col("Точність тональності", "%.2f")})
        st.download_button("Завантажити розмітку (CSV)", mine.drop(columns=["aspects"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                           f"annotations_{dsid}.csv", "text/csv")


PAGE_FUNCS = {"home": page_home, "import": page_import, "datasets": page_datasets, "results": page_results, "compare": page_compare,
              "single": page_single, "experiments": page_experiments, "models": page_models, "annotation": page_annotation}
try:
    PAGE_FUNCS.get(page, page_home)()
except (StorageError, M.ModelLoadError, S.SteamError, D.DatasetError) as exc:
    st.error(str(exc))
except Exception:  # noqa: BLE001  захист сторінки: трасування лише в журналі сервера
    if os.environ.get("MSA_RAISE_ERRORS"):
        raise
    log.exception("unhandled error on page %s", page)
    st.error("На цій сторінці сталася помилка. Подробиці записано в журнал застосунку. Спробуйте ще раз або оновіть сторінку.")
