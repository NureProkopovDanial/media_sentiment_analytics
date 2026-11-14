"""KPIs, temporal trends, aspect statistics, anomaly flags and the evidence-gated decision-support assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from .models import UNCERTAIN, UNSUPPORTED
from .ui.i18n import ASPECTS as ASPECT_UK


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def classified(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that received a definite sentiment label (excludes Uncertain / Unsupported)."""
    return df[~df["predicted"].isin([UNCERTAIN, UNSUPPORTED])]


def compute_kpis(df: pd.DataFrame, classes: list[str], ece: float | None = None) -> dict:
    """KPIs for ONE run (one model, one dataset).

    Denominators (stated explicitly because the thesis formulas must match the program):
      * ``<class>_share``         = n_<class> / n_classified   (share among confidently classified reviews)
      * ``<class>_share_of_all``  = n_<class> / n_reviews      (share among ALL reviews in the run)
      * ``uncertain_share``, ``unsupported_share`` = n / n_reviews
    so that  sum(<class>_share_of_all) + uncertain_share + unsupported_share == 1.
    """
    n = len(df)
    cl = classified(df)
    nc = len(cl)
    k = {"n_reviews": n, "n_classified": nc,
         "n_uncertain": int((df["predicted"] == UNCERTAIN).sum()),
         "n_unsupported": int((df["predicted"] == UNSUPPORTED).sum())}
    k["uncertain_share"] = k["n_uncertain"] / n if n else float("nan")
    k["unsupported_share"] = k["n_unsupported"] / n if n else float("nan")
    k["classified_share"] = nc / n if n else float("nan")
    for c in classes:
        cnt = int((cl["predicted"] == c).sum())
        k[f"n_{c.lower()}"] = cnt
        k[f"{c.lower()}_share"] = cnt / nc if nc else float("nan")
        k[f"{c.lower()}_share_ci95"] = wilson(cnt, nc)
        k[f"{c.lower()}_share_of_all"] = cnt / n if n else float("nan")
    k["denominators"] = {"<class>_share": "n_classified", "<class>_share_of_all": "n_reviews",
                         "uncertain_share": "n_reviews", "unsupported_share": "n_reviews"}
    k["has_neutral_class"] = "Neutral" in classes
    conf = cl["confidence"].dropna()
    k["mean_confidence"] = float(conf.mean()) if len(conf) else float("nan")
    k["confidence_interpretable"] = bool(ece is not None and ece <= 0.10)
    k["ece"] = ece
    lab = df[df["original_label"].isin(classes) & ~df["predicted"].isin([UNCERTAIN, UNSUPPORTED])]
    if len(lab):
        acc = float((lab["original_label"] == lab["predicted"]).mean())
        k["label_agreement"] = {"n": len(lab), "accuracy": acc, "ci95": wilson(int(round(acc * len(lab))), len(lab)),
                                "coverage_of_labeled": len(lab) / max(1, int(df["original_label"].isin(classes).sum()))}
    else:
        k["label_agreement"] = None
    # supplied labels (e.g. Steam recommend flag) summarised separately from model output
    sup = df["original_label"].dropna() if "original_label" in df else pd.Series(dtype=object)
    if len(sup):
        npos = int((sup == "Positive").sum())
        k["supplied_labels"] = {"n": int(len(sup)), "positive_share": npos / len(sup), "positive_ci95": wilson(npos, len(sup))}
    else:
        k["supplied_labels"] = None
    return k


def trends(df: pd.DataFrame, freq: str = "W", min_per_bucket: int = 5) -> pd.DataFrame | None:
    """Positive/negative share and volume per period using REAL review timestamps. Returns None if timestamps are
    missing or cover fewer than two periods (a timeline is never fabricated)."""
    d = classified(df).dropna(subset=["published_at"])
    if d.empty:
        return None
    d = d.assign(period=d["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period({"D": "D", "W": "W", "M": "M"}[freq]).dt.start_time)
    g = d.groupby("period")["predicted"].agg(n="size", positive=lambda s: (s == "Positive").sum(),
                                            negative=lambda s: (s == "Negative").sum()).reset_index()
    if len(g) < 2:
        return None
    g["positive_share"] = g["positive"] / g["n"]
    g["negative_share"] = g["negative"] / g["n"]
    g["reliable"] = g["n"] >= min_per_bucket
    lo_hi = [wilson(int(a), int(b)) for a, b in zip(g["negative"], g["n"])]
    g["negative_ci_low"] = [x[0] for x in lo_hi]
    g["negative_ci_high"] = [x[1] for x in lo_hi]
    return g


def aspect_trends(df: pd.DataFrame, aspects: pd.DataFrame, aspect: str, freq: str = "M") -> pd.DataFrame | None:
    a = aspects[aspects["aspect"] == aspect].merge(df[["review_id", "published_at"]], on="review_id").dropna(subset=["published_at"])
    if a.empty:
        return None
    a = a.assign(period=a["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period({"D": "D", "W": "W", "M": "M"}[freq]).dt.start_time)
    g = a.groupby("period").agg(mentions=("label", "size"), mean_compound=("compound", "mean"),
                                negative_share=("label", lambda s: (s == "Negative").mean())).reset_index()
    return g if len(g) >= 2 else None


def review_level_aspects(aspects: pd.DataFrame) -> pd.DataFrame:
    """Collapse segment-level mentions to ONE verdict per (review, aspect): mean compound -> label.
    `mixed` marks reviews with both a positive and a negative mention of the same aspect."""
    if aspects.empty:
        return pd.DataFrame(columns=["review_id", "aspect", "compound", "segments", "mixed", "label"])
    g = aspects.groupby(["review_id", "aspect"]).agg(
        compound=("compound", "mean"), segments=("label", "size"),
        has_pos=("label", lambda s: (s == "Positive").any()), has_neg=("label", lambda s: (s == "Negative").any()),
        labels=("label", lambda s: tuple(sorted(set(s))))
    ).reset_index()
    g["mixed"] = g["has_pos"] & g["has_neg"]
    # all segments agree -> keep their label; otherwise the mean lexicon score decides
    g["label"] = [ls[0] if len(ls) == 1 else ("Positive" if c >= 0.05 else "Negative" if c <= -0.05 else "Neutral")
                  for ls, c in zip(g["labels"], g["compound"])]
    return g.drop(columns=["has_pos", "has_neg", "labels"])


def aspect_stats(aspects: pd.DataFrame, n_reviews: int, min_mentions: int = 30) -> pd.DataFrame:
    """Per-aspect statistics on the REVIEW level (a review mentioning an aspect three times counts once).

      mentions          = number of reviews mentioning the aspect (n_a)
      segment_mentions  = number of text segments that triggered the aspect
      coverage          = n_a / n_reviews  (n_reviews = all reviews in the run, incl. Uncertain/Unsupported)
      negative_share    = reviews whose verdict for the aspect is Negative / n_a   (Wilson 95% CI)
      reliable          = n_a >= min_mentions
    """
    cols = ["aspect", "mentions", "reviews_mentioning", "segment_mentions", "coverage", "positive_share",
            "negative_share", "neutral_share", "mixed_share", "mean_compound", "negative_ci_low", "negative_ci_high",
            "reliable"]
    if aspects.empty:
        return pd.DataFrame(columns=cols)
    rl = review_level_aspects(aspects)
    seg = aspects.groupby("aspect").size()
    rows = []
    for asp, g in rl.groupby("aspect"):
        n = len(g)
        neg = int((g["label"] == "Negative").sum())
        lo, hi = wilson(neg, n)
        rows.append({"aspect": asp, "mentions": n, "reviews_mentioning": n, "segment_mentions": int(seg.get(asp, n)),
                     "coverage": n / max(n_reviews, 1),
                     "positive_share": (g["label"] == "Positive").mean(), "negative_share": neg / n,
                     "neutral_share": (g["label"] == "Neutral").mean(), "mixed_share": g["mixed"].mean(),
                     "mean_compound": g["compound"].mean(),
                     "negative_ci_low": lo, "negative_ci_high": hi, "reliable": n >= min_mentions})
    return pd.DataFrame(rows, columns=cols).sort_values("mentions", ascending=False).reset_index(drop=True)


def game_summary(frame: pd.DataFrame, aspects: pd.DataFrame, classes: list[str], *, name: str,
                 min_mentions: int = 30, ece: float | None = None) -> dict:
    """Everything the game-comparison page needs for one game (one analysis run)."""
    k = compute_kpis(frame, classes, ece)
    stats = aspect_stats(aspects[aspects["review_id"].isin(frame["review_id"])] if len(aspects) else aspects,
                         len(frame), min_mentions)
    return {"game": name, "kpis": k, "aspects": stats}


def comparison_tables(summaries: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(overview per game, game x aspect negative share, game x aspect mentions)."""
    rows = []
    for s in summaries:
        k = s["kpis"]
        sup = k.get("supplied_labels") or {}
        rows.append({"game": s["game"], "reviews": k["n_reviews"], "classified": k["n_classified"],
                     "recommended_share": sup.get("positive_share"),
                     "recommended_ci_low": (sup.get("positive_ci95") or (None, None))[0],
                     "recommended_ci_high": (sup.get("positive_ci95") or (None, None))[1],
                     "text_positive_share": k.get("positive_share"), "text_negative_share": k.get("negative_share"),
                     "uncertain_share": k["uncertain_share"],
                     "top_aspect": s["aspects"]["aspect"].iloc[0] if len(s["aspects"]) else None})
    over = pd.DataFrame(rows)
    neg = pd.DataFrame({s["game"]: s["aspects"].set_index("aspect")["negative_share"].where(s["aspects"].set_index("aspect")["reliable"])
                        for s in summaries if len(s["aspects"])}).T
    men = pd.DataFrame({s["game"]: s["aspects"].set_index("aspect")["mentions"] for s in summaries if len(s["aspects"])}).T
    return over, neg, men


def representative_excerpts(aspects: pd.DataFrame, reviews: pd.DataFrame, aspect: str, label: str, k: int = 3) -> list[str]:
    g = aspects[(aspects["aspect"] == aspect) & (aspects["label"] == label)].copy()
    if g.empty:
        return []
    g["mag"] = g["compound"].abs()
    return g.sort_values("mag", ascending=False)["snippet"].drop_duplicates().head(k).tolist()


def top_aspects(stats: pd.DataFrame, kind: str, k: int = 3, reliable_only: bool = True) -> pd.DataFrame:
    s = stats[stats["reliable"]] if reliable_only else stats
    col = "negative_share" if kind == "criticized" else "positive_share"
    return s.sort_values([col, "mentions"], ascending=False).head(k)


# ----------------------------------------------------------------------------- anomaly detection (exploratory)
def detect_anomalies(df: pd.DataFrame, *, min_days: int = 14, z_thresh: float = 3.5, min_daily_n: int = 20) -> dict:
    """Exploratory flags only. Volume: robust z-score (median/MAD) of daily counts. Sentiment: two-proportion z-test of a
    day's negative share vs the rest of the period. Assumes roughly stable baseline behaviour; NOT proof of coordinated
    activity (review bombing) - flagged days require further investigation."""
    d = df.dropna(subset=["published_at"])
    if d.empty:
        return {"enabled": False, "reason": "No review timestamps available."}
    day = d["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
    counts = day.value_counts().sort_index()
    counts = counts.reindex(pd.date_range(counts.index.min(), counts.index.max()), fill_value=0)
    if len(counts) < min_days:
        return {"enabled": False, "reason": f"Need at least {min_days} days of history (have {len(counts)})."}
    med = float(counts.median())
    mad = float((counts - med).abs().median()) or max(1.0, 0.1 * med)
    rz = 0.6745 * (counts - med) / mad
    vol = [{"date": str(i.date()), "reviews": int(counts[i]), "robust_z": round(float(z), 2),
            "label": "Review volume spike - requires further investigation"} for i, z in rz.items() if z >= z_thresh and counts[i] >= 5]
    sent = []
    cl = classified(d)
    if len(cl):
        cday = cl["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
        neg = (cl["predicted"] == "Negative")
        N, K = len(cl), int(neg.sum())
        for dt, grp in neg.groupby(cday):
            n, k = len(grp), int(grp.sum())
            if n < min_daily_n or N - n < min_daily_n:
                continue
            p_rest = (K - k) / (N - n)
            pooled = K / N
            se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / (N - n))) or float("inf")
            z = (k / n - p_rest) / se
            if z >= z_thresh:
                sent.append({"date": str(dt.date()), "n": n, "negative_share": round(k / n, 3),
                             "baseline_negative_share": round(p_rest, 3), "z": round(float(z), 2),
                             "label": "Potential sentiment anomaly - requires further investigation"})
    return {"enabled": True, "volume_spikes": vol, "sentiment_anomalies": sent, "days": len(counts),
            "assumptions": "Robust z on daily counts; two-proportion z on daily negative share. Multiple testing is not corrected; "
                           "flags are exploratory and not evidence of coordinated manipulation."}


# ----------------------------------------------------------------------------- decision support
@dataclass
class RiskConfig:
    min_reviews: int = 100            # below this: insufficient evidence
    elevated_negative: float = 0.30   # heuristic, configurable
    watch_negative: float = 0.15      # heuristic, configurable
    min_aspect_mentions: int = 30
    max_uncertain_share: float = 0.35


ASPECT_ACTIONS = {
    "Technical Performance": "Перевірити скарги на продуктивність (частота кадрів, завантаження, проблеми на окремих конфігураціях) і зіставити їх із телеметрією.",
    "Bugs & Stability": "Відібрати найчастіші повідомлення про збої та баги й звірити їх із трекером помилок перед наступним патчем.",
    "Price & Monetization": "Проаналізувати скарги на ціну й внутрішньоігрові покупки та їх зв'язок з ігровим часом.",
    "Multiplayer & Networking": "Перевірити стабільність серверів, матчмейкінг і мережевий код за метриками онлайн-сервісів.",
    "Gameplay & Mechanics": "Обговорити відгуки про геймплей із геймдизайнерами: чи зосереджені скарги на конкретних механіках.",
    "Story & Narrative": "Прочитати типові критичні відгуки про сюжет, щоб зрозуміти, чи йдеться про темп, сценарій або очікування гравців.",
    "Graphics & Visuals": "Перевірити відгуки про графіку на прив'язку до платформ і налаштувань.",
    "Audio & Soundtrack": "Перевірити скарги на звук (зведення, відсутні звуки, озвучення).",
    "Controls & UI": "Переглянути відгуки про керування та інтерфейс; за потреби провести юзабіліті-тестування.",
    "Content & Replayability": "Зіставити відгуки про обсяг контенту та реіграбельність із планом оновлень.",
}


@dataclass
class Assessment:
    level: str                         # "insufficient_evidence" | "elevated" | "watch" | "no_elevated_indicator"
    headline: str
    basis: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def assess(kpis: dict, stats: pd.DataFrame, cfg: RiskConfig | None = None) -> Assessment:
    cfg = cfg or RiskConfig()
    n = kpis["n_classified"]
    warns = []
    if kpis.get("uncertain_share", 0) > cfg.max_uncertain_share:
        warns.append(f"{kpis['uncertain_share']:.0%} прогнозів невизначені; частки нижче описують лише впевнено класифіковані відгуки.")
    if n < cfg.min_reviews:
        return Assessment("insufficient_evidence",
                          f"Недостатньо даних: лише {n} класифікованих відгуків (потрібно щонайменше {cfg.min_reviews}).",
                          [f"Класифіковано {n} відгуків; мінімум — {cfg.min_reviews}."],
                          ["Зберіть більше відгуків, перш ніж робити висновки."], warns)
    neg = kpis.get("negative_share", float("nan"))
    lo, hi = kpis.get("negative_share_ci95", (float("nan"), float("nan")))
    basis = [f"Частка негативних серед класифікованих: {neg:.1%} (95 % ДІ Вільсона {lo:.1%}–{hi:.1%}, n = {n}).",
             f"Евристичні пороги (налаштовуються): увага > {cfg.watch_negative:.0%}, підвищений > {cfg.elevated_negative:.0%}; "
             "застосовуються до НИЖНЬОЇ межі довірчого інтервалу."]
    if lo > cfg.elevated_negative:
        level, head = "elevated", "Підвищений рівень негативу"
    elif lo > cfg.watch_negative:
        level, head = "watch", "Помірно підвищений рівень негативу"
    else:
        level, head = "no_elevated_indicator", "Підвищеного рівня негативу не виявлено"
    recs = []
    crit = top_aspects(stats, "criticized", 3).query("negative_share >= 0.3") if len(stats) else stats
    for _, r in crit.iterrows():
        basis.append(f"Аспект «{ASPECT_UK.get(r['aspect'], r['aspect'])}»: {r['negative_share']:.0%} негативних серед {int(r['mentions'])} відгуків зі згадкою "
                     f"(ДІ {r['negative_ci_low']:.0%}–{r['negative_ci_high']:.0%}).")
        recs.append(ASPECT_ACTIONS.get(r["aspect"], f"Переглянути відгуки про аспект «{r['aspect']}»."))
    unreliable = stats[~stats["reliable"]]["aspect"].tolist() if len(stats) else []
    if unreliable:
        warns.append(f"Аспекти з менш ніж {cfg.min_aspect_mentions} згадками не ранжуються: {', '.join(ASPECT_UK.get(a, a) for a in unreliable)}.")
    if not recs:
        recs.append("Жоден аспект не має достатньо даних для конкретної рекомендації; продовжуйте моніторинг.")
    warns.append("Це індикатор тональності за автоматичною класифікацією тексту, а не оцінка бізнес-ризику. "
                 "Рекомендація Steam і прогнози моделі — лише наближення до тональності.")
    return Assessment(level, head, basis, recs, warns)
