"""Reproducible research experiments for the thesis (run by scripts/run_experiments.py, displayed on the Experiments page).

E1  Recommendation prediction from review text on a multi-game Steam corpus: 4 classical models + majority baseline,
    (a) stratified random split (several seeds) vs (b) leave-one-game-out (LOGO) grouped evaluation.
    NOTE: the target is Steam's `voted_up` RECOMMENDATION flag, not an independent text-sentiment annotation.
E2  Aspect DETECTION on the public ilos-vigil/steam-review-aspect-dataset (CC BY 4.0): dictionary v1 vs dictionary v2
    vs a trained TF-IDF + logistic-regression one-vs-rest baseline. The benchmark labels aspect PRESENCE only
    (no per-aspect sentiment), so only detection is evaluated.
E3  Comparative aspect analytics of several games on the natural (most-recent) sample, with Wilson intervals,
    reliability flags and chi-square tests of between-game differences.

Everything here is deterministic given the seeds; results carry the metadata needed to reproduce them.
"""
from __future__ import annotations

import json
import math
import pickle
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from . import __version__
from . import models as M
from .analytics import aspect_stats, wilson
from .aspects import DICTIONARY_VERSION, GAME_ASPECTS, GAME_ASPECTS_V1, analyse_aspects, detect_aspects
from .config import get_logger
from .lexicon import get_scorer, scorer_status
from .preprocessing import OK, assess_text, guess_language, normalised_key, strip_markup

log = get_logger("experiments")
Progress = Callable[[str], None]
MIN_WORDS = 5
MAX_CHARS = 5000


def _noop(_: str) -> None:
    pass


def environment() -> dict:
    vers = {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "app": __version__}
    try:
        from importlib.metadata import version
        vers["vaderSentiment"] = version("vaderSentiment")
    except Exception:  # noqa: BLE001
        vers["vaderSentiment"] = None
    return vers


# ============================================================================= corpus preparation
@dataclass
class PreparedCorpus:
    df: pd.DataFrame
    exclusions: pd.DataFrame          # per game: raw, and the number removed at each step
    stats: pd.DataFrame               # per game: kept, class balance, length statistics


def prepare_corpus(raw: pd.DataFrame, *, min_words: int = MIN_WORDS, require_english: bool = True) -> PreparedCorpus:
    """Clean a raw multi-game Steam corpus (columns: app_id, game, text, label, ...).

    Steps, in order, each counted per game: empty text -> unprocessable (no letters) -> too short (< min_words words)
    -> not English by heuristic (only if require_english) -> exact duplicate after normalisation (first kept,
    across the WHOLE corpus so the same copy-paste review cannot sit in two games) -> missing label.
    """
    df = raw.copy()
    # truncate first, so duplicate detection sees exactly the text the models will see
    df["text"] = df["text"].astype("string").fillna("").str.slice(0, MAX_CHARS)
    steps: list[tuple[str, pd.Series]] = []
    plain = df["text"].map(lambda t: strip_markup(str(t)).strip())
    m_empty = plain.str.len() == 0
    steps.append(("empty", m_empty))
    status = df["text"].map(assess_text)
    m_unproc = (status != OK) & ~m_empty
    steps.append(("unprocessable", m_unproc))
    nwords = plain.str.split().str.len().fillna(0)
    m_short = (nwords < min_words) & ~m_empty & ~m_unproc
    steps.append(("too_short", m_short))
    alive = ~(m_empty | m_unproc | m_short)
    lang = pd.Series("unknown", index=df.index)
    lang[alive] = df.loc[alive, "text"].map(guess_language)
    m_lang = alive & (lang != "en") if require_english else pd.Series(False, index=df.index)
    steps.append(("not_english_heuristic", m_lang))
    alive &= ~m_lang
    key = plain.str.lower().map(normalised_key)
    dup = pd.Series(False, index=df.index, dtype=bool)
    dup.loc[alive] = key[alive].duplicated(keep="first").to_numpy(dtype=bool)
    steps.append(("duplicate_text", dup))
    alive &= ~dup
    m_nolab = alive & ~df["label"].isin(["Positive", "Negative"])
    steps.append(("missing_label", m_nolab))
    alive &= ~m_nolab
    ex_rows = []
    for g, idx in df.groupby("game").groups.items():
        r = {"game": g, "raw": len(idx)}
        for name, mask in steps:
            r[name] = int(mask.loc[idx].sum())
        r["kept"] = int(alive.loc[idx].sum())
        ex_rows.append(r)
    ex = pd.DataFrame(ex_rows)
    tot = ex.drop(columns="game").sum().to_dict()
    ex = pd.concat([ex, pd.DataFrame([{"game": "TOTAL", **tot}])], ignore_index=True)
    out = df[alive].copy()
    out["n_words"] = nwords[alive].astype(int)
    out["n_chars"] = out["text"].str.len()
    out = out.reset_index(drop=True)
    st = corpus_stats(out)
    return PreparedCorpus(out, ex, st)


def corpus_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, d in list(df.groupby("game")) + [("TOTAL", df)]:
        r = {"game": g, "reviews": len(d), "recommended": int((d["label"] == "Positive").sum()),
             "not_recommended": int((d["label"] == "Negative").sum())}
        r["recommended_share"] = r["recommended"] / max(len(d), 1)
        if "sample_natural" in d:
            nat = d[d["sample_natural"].astype(bool)]
            r["natural_sample"] = len(nat)
            r["natural_recommended_share"] = float((nat["label"] == "Positive").mean()) if len(nat) else float("nan")
        r.update({"words_median": float(d["n_words"].median()), "words_mean": float(d["n_words"].mean()),
                  "words_p90": float(d["n_words"].quantile(0.9)), "chars_median": float(d["n_chars"].median())})
        if "published_at" in d and d["published_at"].notna().any():
            ts = pd.to_datetime(d["published_at"], utc=True, errors="coerce")
            r["date_min"], r["date_max"] = str(ts.min().date()), str(ts.max().date())
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================= E1 helpers
MODELS_E1 = ["logreg", "nb", "rf", "svm_cal"]
CLASSES = ["Negative", "Positive"]


@dataclass
class FitResult:
    kind: str
    metrics: dict
    pred: np.ndarray
    proba: np.ndarray | None
    pipe: object | None = None


def _fit_eval(kind: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, seed: int,
              keep_pipe: bool = False) -> FitResult:
    y_te = test["label"].to_numpy()
    if kind == "majority":
        maj = train["label"].mode().iloc[0]
        pred = np.array([maj] * len(test))
        proba = np.tile([1.0 if c == maj else 0.0 for c in CLASSES], (len(test), 1))
        m = M.compute_metrics(y_te, pred, proba, CLASSES, seed)
        m.update(train_seconds=0.0, inference_ms_per_1000=0.0, model_size_bytes=0, abstention=None)
        return FitResult(kind, m, pred, proba)
    pipe = M.build_pipeline(kind, None, seed)
    t0 = time.perf_counter()
    pipe.fit(train["text"].tolist(), train["label"].to_numpy())
    tr_s = time.perf_counter() - t0
    classes = list(pipe.classes_)
    thr = M.choose_abstention_threshold(pipe.predict_proba(val["text"].tolist()), val["label"].to_numpy(), classes) if len(val) >= 20 else 0.5
    t0 = time.perf_counter()
    proba = pipe.predict_proba(test["text"].tolist())
    inf_s = time.perf_counter() - t0
    proba = proba[:, [classes.index(c) for c in CLASSES]]
    pred = np.asarray(CLASSES)[proba.argmax(axis=1)]
    m = M.compute_metrics(y_te, pred, proba, CLASSES, seed)
    conf = proba.max(axis=1)
    cov = conf >= thr
    m["abstention"] = {"threshold": thr, "coverage": float(cov.mean()),
                       "accuracy_on_covered": float((pred[cov] == y_te[cov]).mean()) if cov.any() else None}
    m["train_seconds"] = round(tr_s, 3)
    m["inference_ms_per_1000"] = round(inf_s / max(len(test), 1) * 1e6, 2)
    m["model_size_bytes"] = len(pickle.dumps(pipe))
    return FitResult(kind, m, pred, proba, pipe if keep_pipe else None)


def _flat(kind: str, m: dict, **extra) -> dict:
    cr = m["classification_report"]
    row = {"model": "Majority baseline" if kind == "majority" else M.MODEL_KINDS[kind], "kind": kind, **extra,
           "n_test": m["n_eval"], "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
           "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
           "macro_f1_ci_low": m["macro_f1_ci95"][0], "macro_f1_ci_high": m["macro_f1_ci95"][1],
           "precision_neg": cr["Negative"]["precision"], "recall_neg": cr["Negative"]["recall"], "f1_neg": cr["Negative"]["f1-score"],
           "precision_pos": cr["Positive"]["precision"], "recall_pos": cr["Positive"]["recall"], "f1_pos": cr["Positive"]["f1-score"],
           "roc_auc": m.get("roc_auc"), "ece": m.get("ece") if m.get("abstention") is not None else None,
           "train_seconds": m["train_seconds"], "inference_ms_per_1000": m["inference_ms_per_1000"],
           "model_size_kb": round(m["model_size_bytes"] / 1024, 1),
           "abstain_threshold": (m.get("abstention") or {}).get("threshold"),
           "coverage": (m.get("abstention") or {}).get("coverage"),
           "cm": json.dumps(m["confusion_matrix"])}
    return row


def stratified_split(df: pd.DataFrame, seed: int, val: float = 0.15, test: float = 0.15):
    strat = df["game"].astype(str) + "|" + df["label"].astype(str)      # keep every game's class mix in each part
    if strat.value_counts().min() < 3:
        strat = df["label"]
    rest, te = train_test_split(df, test_size=test, random_state=seed, stratify=strat)
    s2 = strat.loc[rest.index]
    if s2.value_counts().min() < 2:
        s2 = rest["label"]
    tr, va = train_test_split(rest, test_size=val / (1 - test), random_state=seed, stratify=s2)
    return tr, va, te


def split_integrity(train: pd.DataFrame, test: pd.DataFrame, group_col: str = "game") -> dict:
    ktr = set(train["text"].map(normalised_key))
    return {"exact_duplicate_test_in_train": int(test["text"].map(normalised_key).isin(ktr).sum()),
            "groups_in_both": sorted(set(train[group_col]) & set(test[group_col])),
            "id_overlap": int(len(set(train["review_id"]) & set(test["review_id"])))}


def run_e1(df: pd.DataFrame, *, seeds: tuple[int, ...] = (42, 43, 44), kinds: list[str] | None = None,
           progress: Progress = _noop, keep_models_seed: int | None = 42) -> dict:
    """Returns a dict of DataFrames + metadata (see module docstring)."""
    kinds = list(kinds or MODELS_E1)
    all_kinds = ["majority"] + kinds
    games = sorted(df["game"].unique())
    rand_rows, per_game_rows, cms, kept = [], [], {}, {}
    integrity = {}
    for seed in seeds:
        tr, va, te = stratified_split(df, seed)
        integrity[f"random_seed{seed}"] = split_integrity(tr, te) | {"n_train": len(tr), "n_val": len(va), "n_test": len(te)}
        for k in all_kinds:
            progress(f"E1 random split seed={seed}: {k}")
            fr = _fit_eval(k, tr, va, te, seed, keep_pipe=(seed == keep_models_seed and k != "majority"))
            rand_rows.append(_flat(k, fr.metrics, split="random", seed=seed, n_train=len(tr)))
            if seed == seeds[0]:
                cms[k] = fr.metrics["confusion_matrix"]
                for g in games:
                    mk = (te["game"] == g).to_numpy()
                    if mk.sum() >= 10:
                        y = te["label"].to_numpy()[mk]
                        per_game_rows.append({"model": k, "game": g, "split": "random", "n_test": int(mk.sum()),
                                              "macro_f1": f1_score(y, fr.pred[mk], average="macro", labels=CLASSES, zero_division=0),
                                              "balanced_accuracy": _bal_acc(y, fr.pred[mk])})
            if fr.pipe is not None:
                kept[k] = {"pipe": fr.pipe, "metrics": fr.metrics, "split": integrity[f"random_seed{seed}"], "seed": seed}
    logo_rows = []
    for g in games:
        test = df[df["game"] == g]
        rest = df[df["game"] != g]
        if test["label"].nunique() < 2 or len(test) < 20:
            continue
        tr, va = train_test_split(rest, test_size=0.15, random_state=seeds[0],
                                  stratify=rest["game"].astype(str) + "|" + rest["label"].astype(str))
        integrity[f"logo_{g}"] = split_integrity(tr, test) | {"n_train": len(tr), "n_val": len(va), "n_test": len(test)}
        for k in all_kinds:
            progress(f"E1 leave-one-game-out [{g}]: {k}")
            fr = _fit_eval(k, tr, va, test, seeds[0])
            logo_rows.append(_flat(k, fr.metrics, split="logo", seed=seeds[0], held_out_game=g, n_train=len(tr)))
            per_game_rows.append({"model": k, "game": g, "split": "logo", "n_test": len(test),
                                  "macro_f1": fr.metrics["macro_f1"], "balanced_accuracy": fr.metrics["balanced_accuracy"]})
    rand = pd.DataFrame(rand_rows)
    logo = pd.DataFrame(logo_rows)
    summary = _summarise(rand, logo)
    per_game = pd.DataFrame(per_game_rows)
    paired = None
    if len(per_game):
        pv = per_game.pivot_table(index=["model", "game"], columns="split", values="macro_f1").reset_index()
        if {"random", "logo"} <= set(pv.columns):
            pv["drop_random_minus_logo"] = pv["random"] - pv["logo"]
            paired = pv
    return {"random": rand, "logo": logo, "summary": summary, "per_game": per_game, "paired": paired,
            "confusion_random_seed0": cms, "integrity": integrity, "kept_models": kept,
            "config": {"seeds": list(seeds), "models": kinds, "val": 0.15, "test": 0.15,
                       "stratify": "game x label", "target": "Steam voted_up (recommendation)",
                       "classes": CLASSES, "tfidf": "word 1-2-grams, min_df=2, sublinear tf, negation marking",
                       "threshold": "abstention threshold chosen on validation; metrics use argmax (no abstention)"}}


def _bal_acc(y, p) -> float:
    rs = [float((p[y == c] == c).mean()) for c in CLASSES if (y == c).any()]
    return float(np.mean(rs)) if rs else float("nan")


def _summarise(rand: pd.DataFrame, logo: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = ["macro_f1", "balanced_accuracy", "accuracy", "f1_neg", "f1_pos", "roc_auc", "ece",
               "train_seconds", "inference_ms_per_1000", "model_size_kb"]
    for split, d in (("random", rand), ("logo", logo)):
        if d.empty:
            continue
        for model, g in d.groupby("model", sort=False):
            r = {"model": model, "split": split, "runs": len(g)}
            for m in metrics:
                v = pd.to_numeric(g[m], errors="coerce")
                r[f"{m}_mean"] = float(v.mean()) if v.notna().any() else None
                r[f"{m}_std"] = float(v.std(ddof=1)) if v.notna().sum() > 1 else None
            rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================= E2: aspect detection benchmark
BENCH_LABELS = ["Recommended", "Story", "Gameplay", "Visual", "Audio", "Technical", "Price", "Suggestion"]
BENCH_ASPECTS = ["Story", "Gameplay", "Visual", "Audio", "Technical", "Price"]
# our aspect -> benchmark aspect (Multiplayer and Content have no counterpart; Recommended/Suggestion are not aspects)
ASPECT_MAP = {"Story & Narrative": "Story", "Gameplay & Mechanics": "Gameplay", "Controls & UI": "Gameplay",
              "Graphics & Visuals": "Visual", "Audio & Soundtrack": "Audio", "Technical Performance": "Technical",
              "Bugs & Stability": "Technical", "Price & Monetization": "Price"}
BENCH_SOURCE = {"name": "ilos-vigil/steam-review-aspect-dataset", "url": "https://huggingface.co/datasets/ilos-vigil/steam-review-aspect-dataset",
                "license": "CC BY 4.0", "size": "900 train + 200 test English Steam reviews",
                "annotation": "multi-label aspect presence, single annotator (dataset author); no per-aspect sentiment"}


def bench_frame(rows: list[dict], split: str) -> pd.DataFrame:
    recs = []
    for i, r in enumerate(rows):
        lab = list(r["labels"])
        if len(lab) != len(BENCH_LABELS):
            raise ValueError(f"unexpected label vector length {len(lab)}")
        recs.append({"bench_id": f"{split}-{i}", "split": split, "appid": r.get("appid"), "text": r["review"],
                     **{a: int(round(v)) for a, v in zip(BENCH_LABELS, lab)}})
    return pd.DataFrame(recs)


def dictionary_predict(texts: list[str], profile: dict[str, list[str]]) -> tuple[pd.DataFrame, list[dict]]:
    preds, hits_all = [], []
    for t in texts:
        hits = detect_aspects(t, profile)
        mapped: dict[str, list[str]] = {}
        for a, kws in hits.items():
            if a in ASPECT_MAP:
                mapped.setdefault(ASPECT_MAP[a], []).extend(k.lower() for k in kws)
        preds.append({b: int(b in mapped) for b in BENCH_ASPECTS})
        hits_all.append(mapped)
    return pd.DataFrame(preds), hits_all


def _bench_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=M._prep, tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50_000)


def trained_aspect_baseline(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    vec = _bench_tfidf()
    xtr = vec.fit_transform(train["text"].tolist())
    xte = vec.transform(test["text"].tolist())
    preds, info = {}, {}
    for a in BENCH_ASPECTS:
        y = train[a].to_numpy()
        if y.min() == y.max():
            preds[a] = np.full(len(test), y[0])
            continue
        clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, random_state=seed)
        clf.fit(xtr, y)
        preds[a] = clf.predict(xte)
        top = np.argsort(clf.coef_[0])[::-1][:10]
        info[a] = [vec.get_feature_names_out()[i] for i in top]
    return pd.DataFrame(preds), info


def multilabel_scores(gold: pd.DataFrame, pred: pd.DataFrame, method: str, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    rows = []
    for a in BENCH_ASPECTS:
        p, r, f, s = precision_recall_fscore_support(gold[a], pred[a], average="binary", zero_division=0)
        tp = int(((gold[a] == 1) & (pred[a] == 1)).sum())
        rows.append({"method": method, "aspect": a, "precision": p, "recall": r, "f1": f, "support": int(gold[a].sum()),
                     "predicted": int(pred[a].sum()), "tp": tp, "fp": int(pred[a].sum()) - tp, "fn": int(gold[a].sum()) - tp})
    per = pd.DataFrame(rows)
    g, p = gold[BENCH_ASPECTS].to_numpy(), pred[BENCH_ASPECTS].to_numpy()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(g), len(g))
        boots.append(f1_score(g[i], p[i], average="macro", zero_division=0))
    summ = {"method": method, "macro_precision": float(per["precision"].mean()), "macro_recall": float(per["recall"].mean()),
            "macro_f1": float(per["f1"].mean()), "micro_f1": float(f1_score(g, p, average="micro", zero_division=0)),
            "macro_f1_ci_low": float(np.percentile(boots, 2.5)), "macro_f1_ci_high": float(np.percentile(boots, 97.5)),
            "n": int(len(g))}
    return per, summ


def keyword_error_table(gold: pd.DataFrame, pred: pd.DataFrame, hits: list[dict], method: str) -> pd.DataFrame:
    """Which keywords produced false positives (and how often they were right) - for the error analysis."""
    rows: dict[tuple, dict] = {}
    for i, h in enumerate(hits):
        for a, kws in h.items():
            ok = bool(gold.iloc[i][a])
            for k in set(kws):
                r = rows.setdefault((a, k), {"method": method, "aspect": a, "keyword": k, "tp_reviews": 0, "fp_reviews": 0})
                r["tp_reviews" if ok else "fp_reviews"] += 1
    t = pd.DataFrame(rows.values())
    if t.empty:
        return t
    t["precision"] = t["tp_reviews"] / (t["tp_reviews"] + t["fp_reviews"])
    return t.sort_values(["fp_reviews", "tp_reviews"], ascending=[False, False]).reset_index(drop=True)


def error_examples(gold: pd.DataFrame, pred: pd.DataFrame, hits: list[dict] | None, method: str, k: int = 5) -> pd.DataFrame:
    rows = []
    for a in BENCH_ASPECTS:
        for kind, mask in (("false_positive", (pred[a] == 1) & (gold[a] == 0)), ("false_negative", (pred[a] == 0) & (gold[a] == 1))):
            for i in np.where(mask.to_numpy())[0][:k]:
                rows.append({"method": method, "aspect": a, "error": kind, "bench_id": gold.iloc[i]["bench_id"],
                             "trigger": ", ".join(hits[i].get(a, [])) if hits else "",
                             "excerpt": " ".join(str(gold.iloc[i]["text"]).split())[:200]})
    return pd.DataFrame(rows)


def run_e2(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42, progress: Progress = _noop) -> dict:
    progress("E2: dictionary v1 / v2 on the test split")
    out_per, out_sum, kw_tables, examples = [], [], [], []
    for name, prof, gold in (("Dictionary v1 (v3.0)", GAME_ASPECTS_V1, test), ("Dictionary v2 (v3.1)", GAME_ASPECTS, test)):
        pred, hits = dictionary_predict(gold["text"].tolist(), prof)
        per, summ = multilabel_scores(gold.reset_index(drop=True), pred, name, seed)
        out_per.append(per)
        out_sum.append(summ | {"evaluated_on": f"test ({len(test)})"})
        kw_tables.append(keyword_error_table(gold.reset_index(drop=True), pred, hits, name))
        examples.append(error_examples(gold.reset_index(drop=True), pred, hits, name))
    progress("E2: trained TF-IDF + logistic regression (one-vs-rest) baseline")
    pred, info = trained_aspect_baseline(train, test, seed)
    tname = f"TF-IDF + LogReg (trained on {len(train)})"
    per, summ = multilabel_scores(test.reset_index(drop=True), pred, tname, seed)
    out_per.append(per)
    out_sum.append(summ | {"evaluated_on": f"test ({len(test)})"})
    examples.append(error_examples(test.reset_index(drop=True), pred, None, tname))
    # supplementary: dictionaries are untrained, so they can also be scored on all 1100 reviews
    both = pd.concat([train, test], ignore_index=True)
    for name, prof in (("Dictionary v1 (v3.0)", GAME_ASPECTS_V1), ("Dictionary v2 (v3.1)", GAME_ASPECTS)):
        p2, _ = dictionary_predict(both["text"].tolist(), prof)
        _, s2 = multilabel_scores(both, p2, name, seed)
        out_sum.append(s2 | {"evaluated_on": f"train+test ({len(both)}), supplementary"})
    prevalence = {a: {"train": float(train[a].mean()), "test": float(test[a].mean())} for a in BENCH_LABELS}
    return {"per_aspect": pd.concat(out_per, ignore_index=True), "summary": pd.DataFrame(out_sum),
            "keywords": pd.concat([t for t in kw_tables if len(t)], ignore_index=True) if any(len(t) for t in kw_tables) else pd.DataFrame(),
            "examples": pd.concat(examples, ignore_index=True), "trained_top_features": info,
            "config": {"source": BENCH_SOURCE, "mapping": ASPECT_MAP, "evaluated_aspects": BENCH_ASPECTS,
                       "excluded_benchmark_labels": ["Recommended", "Suggestion"],
                       "unmapped_system_aspects": ["Multiplayer & Networking", "Content & Replayability"],
                       "label_prevalence": prevalence, "seed": seed,
                       "protocol": "Dictionaries are not fitted to the benchmark; v2 was written before the benchmark was "
                                   "evaluated. The trained baseline sees only the 900 train reviews. Primary scores: 200 test reviews."}}


# ============================================================================= E3: game comparison
def review_aspects_frame(df: pd.DataFrame, profile: dict | None = None) -> pd.DataFrame:
    prof = profile or GAME_ASPECTS
    sc = get_scorer()
    rows = []
    for rid, t in zip(df["review_id"], df["text"]):
        for m in analyse_aspects(t, prof, sc).mentions:
            rows.append((rid, m.aspect, m.label, m.compound, m.snippet, m.matched))
    return pd.DataFrame(rows, columns=["review_id", "aspect", "label", "compound", "snippet", "matched"])


def chi2_between_games(aspect_long: pd.DataFrame, min_mentions: int = 30) -> pd.DataFrame:
    """Per aspect: chi-square test of independence (game x {negative, not negative}) over reliable games, Cramer's V,
    Holm-adjusted p-values across aspects."""
    from scipy.stats import chi2_contingency
    rows = []
    for a, d in aspect_long.groupby("aspect"):
        d = d[d["mentions"] >= min_mentions]
        if len(d) < 2:
            continue
        neg = (d["negative_share"] * d["mentions"]).round().astype(int).to_numpy()
        tab = np.vstack([neg, d["mentions"].to_numpy() - neg]).T
        if (tab.sum(axis=0) == 0).any():
            continue
        chi2, p, dof, _ = chi2_contingency(tab)
        v = math.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1)))
        rows.append({"aspect": a, "games": len(d), "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v,
                     "min_neg_share": float(d["negative_share"].min()), "max_neg_share": float(d["negative_share"].max())})
    t = pd.DataFrame(rows)
    if len(t):
        order = np.argsort(t["p_value"].to_numpy())
        m = len(t)
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * t["p_value"].iloc[i]))
            adj[i] = running
        t["p_holm"] = adj
        t["significant_0.05"] = t["p_holm"] < 0.05
    return t


def run_e3(df: pd.DataFrame, *, seed: int = 42, min_mentions: int = 30, progress: Progress = _noop) -> dict:
    """df = prepared corpus (all samples). Statistics use only `sample_natural` rows; the text classifier for game g
    is a logistic regression trained WITHOUT game g (leave-one-game-out), so no game is scored by a model that saw it."""
    nat = df[df["sample_natural"].astype(bool)].copy()
    games = sorted(nat["game"].unique())
    over_rows, long_rows, monthly = [], [], []
    asp_all = []
    for g in games:
        progress(f"E3: {g}")
        d = nat[nat["game"] == g]
        rest = df[df["game"] != g]
        tr, va = train_test_split(rest, test_size=0.15, random_state=seed, stratify=rest["label"])
        pipe = M.build_pipeline("logreg", None, seed).fit(tr["text"].tolist(), tr["label"].to_numpy())
        thr = M.choose_abstention_threshold(pipe.predict_proba(va["text"].tolist()), va["label"].to_numpy(), list(pipe.classes_))
        pr = M.Predictor(pipe, {"name": "logreg-logo", "model_id": f"logo-{g}", "abstain_threshold": thr}).predict(d["text"].tolist())
        n = len(d)
        k_rec = int((d["label"] == "Positive").sum())
        lab = pr["label"].to_numpy()
        ncl = int(np.isin(lab, CLASSES).sum())
        k_tpos = int((lab == "Positive").sum())
        agree_mask = np.isin(lab, CLASSES)
        agree = float((lab[agree_mask] == d["label"].to_numpy()[agree_mask]).mean()) if agree_mask.any() else float("nan")
        rlo, rhi = wilson(k_rec, n)
        tlo, thi = wilson(k_tpos, ncl)
        asp = review_aspects_frame(d)
        asp_all.append(asp.assign(game=g))
        st = aspect_stats(asp, n, min_mentions)
        over_rows.append({"game": g, "genre": d["genre"].iloc[0] if "genre" in d else None, "reviews": n,
                          "recommended_share": k_rec / n, "recommended_ci_low": rlo, "recommended_ci_high": rhi,
                          "text_positive_share_of_classified": k_tpos / ncl if ncl else float("nan"),
                          "text_positive_ci_low": tlo, "text_positive_ci_high": thi,
                          "text_uncertain_share": float((lab == M.UNCERTAIN).mean()),
                          "text_vs_recommendation_agreement": agree,
                          "reviews_with_any_aspect": int(asp["review_id"].nunique()) if len(asp) else 0,
                          "most_mentioned_aspect": st["aspect"].iloc[0] if len(st) else None,
                          "most_negative_reliable_aspect": (st[st["reliable"]].sort_values("negative_share", ascending=False)["aspect"].iloc[0]
                                                            if st["reliable"].any() else None),
                          "most_positive_reliable_aspect": (st[st["reliable"]].sort_values("positive_share", ascending=False)["aspect"].iloc[0]
                                                            if st["reliable"].any() else None)})
        for _, r in st.iterrows():
            long_rows.append({"game": g, **r.to_dict()})
        if "published_at" in d and d["published_at"].notna().any():
            ts = pd.to_datetime(d["published_at"], utc=True, errors="coerce").dt.tz_convert(None).dt.to_period("M").dt.start_time
            mm = d.assign(month=ts).groupby("month").agg(reviews=("label", "size"),
                                                         recommended_share=("label", lambda s: (s == "Positive").mean())).reset_index()
            monthly.append(mm.assign(game=g))
    over = pd.DataFrame(over_rows)
    long = pd.DataFrame(long_rows)
    chi = chi2_between_games(long, min_mentions) if len(long) else pd.DataFrame()
    return {"overview": over, "aspects_long": long, "chi2": chi,
            "monthly": pd.concat(monthly, ignore_index=True) if monthly else pd.DataFrame(),
            "aspect_mentions": pd.concat(asp_all, ignore_index=True) if asp_all else pd.DataFrame(),
            "config": {"sample": "sample_natural (most recent reviews per game, all recommendation types)",
                       "classifier": "logistic regression trained leave-one-game-out (never saw the scored game)",
                       "aspect_dictionary": DICTIONARY_VERSION, "scorer": scorer_status(), "min_mentions": min_mentions,
                       "aspect_negative_share": "reviews whose verdict for the aspect is Negative / reviews mentioning it",
                       "seed": seed}}


def manifest(extra: dict | None = None) -> dict:
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "environment": environment(),
            **(extra or {})}
