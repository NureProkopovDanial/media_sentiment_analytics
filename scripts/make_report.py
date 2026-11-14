#!/usr/bin/env python3
"""Build docs/RESULTS.md (Ukrainian) from the CSV/JSON files in results/. Numbers are copied, never typed by hand.

    python scripts/make_report.py
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs" / "RESULTS.md"


def read(name: str) -> pd.DataFrame | None:
    p = RES / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def f(x, d=3, pct=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, (int, float)):
        return f"{x * 100:.{max(d - 2, 0)}f} %" if pct else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    return str(x)


def md(df: pd.DataFrame, cols: dict[str, tuple[str, callable]]) -> str:
    """cols: {column: (header, formatter)}"""
    keys = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols[c][0] for c in keys) + " |", "|" + "---|" * len(keys)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(cols[c][1](r[c]) for c in keys) + " |")
    return "\n".join(lines)


def ms(row, m, d=3) -> str:
    mean, sd = row.get(f"{m}_mean"), row.get(f"{m}_std")
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "–"
    return f"{mean:.{d}f}" + (f" ± {sd:.{d}f}" if isinstance(sd, float) and not math.isnan(sd) else "")


def main() -> int:
    man = json.loads((RES / "manifest.json").read_text(encoding="utf-8")) if (RES / "manifest.json").exists() else {}
    L = [f"# Результати експериментів Media Sentiment Analytics", "",
         f"_Файл згенеровано автоматично скриптом `scripts/make_report.py` {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC "
         f"з таблиць у `results/`. Усі числа отримано програмою на реальних даних; інтерпретацію див. `docs/THESIS_MATERIALS.md`._", ""]
    if not man:
        L.append("**Результатів ще немає.** Запустіть `python scripts/run_all.py`.")
        OUT.write_text("\n".join(L), encoding="utf-8")
        return 0
    env = man.get("environment", {})
    L += ["## 0. Середовище й відтворюваність", "",
          f"- Дата обчислення: {man.get('created_at')}; Python {env.get('python')}, scikit-learn {env.get('sklearn')}, "
          f"pandas {env.get('pandas')}, numpy {env.get('numpy')}, vaderSentiment {env.get('vaderSentiment') or 'не встановлено'}, застосунок {env.get('app')}.",
          "- Відтворення: `python scripts/collect_steam_corpus.py` → `python scripts/run_experiments.py` → `python scripts/make_report.py`.",
          "- Фіксовані seed: див. розділи нижче; параметри — у `results/manifest.json`.", ""]

    c = man.get("corpus")
    st = read("corpus_stats.csv")
    ex = read("corpus_exclusions.csv")
    if c and st is not None:
        L += ["## 1. Дані: корпус відгуків Steam", "",
              f"Джерело — офіційний Steam Web API `IUserReviewsService/GetAppReviews/v1`, англомовні відгуки, дата збору {str(c.get('collected_at'))[:10]}. "
              f"Зібрано **{c.get('raw_rows'):,}** відгуків, після очищення залишено **{c.get('kept_rows'):,}**. "
              f"Мінімальна довжина — {c.get('min_words')} слів; мова — {c.get('language_filter')}.", "",
              "Для кожної гри зібрано дві вибірки: *природну* (найновіші відгуки всіх типів; використовується для порівняння ігор, E3) "
              "та *збалансовану* (однакова кількість рекомендованих і не рекомендованих відгуків; додана, щоб E1 мав достатньо негативних прикладів). "
              "Тому частка рекомендацій у корпусі E1 не дорівнює природній частці в Steam.", "",
              "**Таблиця 1.1 – Склад корпусу**", "",
              md(st, {"game": ("Гра", str), "reviews": ("Відгуків", str), "recommended_share": ("Частка «рекомендую» (весь корпус)", lambda x: f(x, 3, True)),
                      "natural_sample": ("Природна вибірка", lambda x: f(x)), "natural_recommended_share": ("«Рекомендую» у природній вибірці", lambda x: f(x, 3, True)),
                      "words_median": ("Медіана слів", lambda x: f(x, 0)), "date_min": ("Від", str), "date_max": ("До", str)}), ""]
        if ex is not None:
            L += ["**Таблиця 1.2 – Виключені записи (послідовно за кроками обробки)**", "",
                  md(ex, {"game": ("Гра", str), "raw": ("Отримано", str), "empty": ("Порожні", str), "unprocessable": ("Без літер", str),
                          "too_short": ("Закороткі", str), "not_english_heuristic": ("Не англ.", str), "duplicate_text": ("Дублікати", str),
                          "missing_label": ("Без мітки", str), "kept": ("Залишено", str)}), ""]

    e1 = read("e1_summary.csv")
    if e1 is not None and len(e1):
        cfg = man.get("e1", {}).get("config", {})
        L += ["## 2. Експеримент E1 – порівняння моделей", "",
              f"Задача: передбачення рекомендації Steam (`voted_up`) за текстом відгуку (це **не** тональність тексту). "
              f"Ознаки: {cfg.get('tfidf')}. Схеми оцінювання: (а) випадковий стратифікований поділ 70/15/15 (seed {cfg.get('seeds')}); "
              "(б) leave-one-game-out (навчання на 7 іграх, тест на 8-й). Валідаційна частина використовується лише для порогу відмови.", "",
              "**Таблиця 2.1 – Якість моделей (середнє ± ст. відхилення)**", "",
              "| Модель | Схема | Macro-F1 | Balanced acc. | F1 (Negative) | ROC-AUC | ECE | Навчання, с | мс / 1000 відг. | Розмір, КБ |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in e1.iterrows():
            L.append(f"| {r['model']} | {'випадковий' if r['split'] == 'random' else 'leave-one-game-out'} | {ms(r, 'macro_f1')} | "
                     f"{ms(r, 'balanced_accuracy')} | {ms(r, 'f1_neg')} | {ms(r, 'roc_auc')} | {ms(r, 'ece')} | {ms(r, 'train_seconds', 2)} | "
                     f"{ms(r, 'inference_ms_per_1000', 1)} | {ms(r, 'model_size_kb', 0)} |")
        L.append("")
        real = e1[e1["model"] != "Majority baseline"]
        for split, nm in (("random", "випадковому поділі"), ("logo", "leave-one-game-out")):
            d = real[real["split"] == split].sort_values("macro_f1_mean", ascending=False)
            if len(d):
                L.append(f"- Найвищий середній macro-F1 при {nm}: **{d.iloc[0]['model']}** ({d.iloc[0]['macro_f1_mean']:.3f}).")
        pv = read("e1_random_vs_logo_per_game.csv")
        if pv is not None and len(pv):
            lr = pv[pv["model"] == "logreg"]
            if len(lr):
                L += [f"- Logistic Regression: середня різниця macro-F1 «випадковий поділ − LOGO» по іграх = "
                      f"{lr['drop_random_minus_logo'].mean():+.3f} (мін. {lr['drop_random_minus_logo'].min():+.3f}, макс. {lr['drop_random_minus_logo'].max():+.3f}).", "",
                      "**Таблиця 2.2 – Macro-F1 по іграх (Logistic Regression)**", "",
                      md(lr.sort_values("logo"), {"game": ("Гра", str), "random": ("Випадковий поділ", lambda x: f(x)),
                                                  "logo": ("LOGO", lambda x: f(x)), "drop_random_minus_logo": ("Різниця", lambda x: f"{x:+.3f}")})]
        L += ["", "![E1 macro-F1](../results/e1_macro_f1.png)", "", "![E1 confusion](../results/e1_confusion_matrices.png)", "",
              "![E1 per game](../results/e1_per_game_logreg.png)", ""]

    e2 = read("e2_summary.csv")
    if e2 is not None and len(e2):
        L += ["## 3. Експеримент E2 – якість виявлення аспектів", "",
              "Еталон: ilos-vigil/steam-review-aspect-dataset (CC BY 4.0; 900 навчальних + 200 тестових англомовних відгуків Steam; "
              "розмітка наявності 8 аспектів одним анотатором; тональність аспектів не розмічена). Оцінюється лише **виявлення** аспектів. "
              "Відповідність: Story ← Story & Narrative; Gameplay ← Gameplay & Mechanics + Controls & UI; Visual ← Graphics & Visuals; "
              "Audio ← Audio & Soundtrack; Technical ← Technical Performance + Bugs & Stability; Price ← Price & Monetization.", "",
              "**Таблиця 3.1 – Підсумкові показники**", "",
              md(e2, {"method": ("Метод", str), "evaluated_on": ("Оцінено на", str), "macro_precision": ("Macro-P", f), "macro_recall": ("Macro-R", f),
                      "macro_f1": ("Macro-F1", f), "macro_f1_ci_low": ("95% ДІ (низ)", f), "macro_f1_ci_high": ("95% ДІ (верх)", f), "micro_f1": ("Micro-F1", f)}), ""]
        per = read("e2_per_aspect.csv")
        if per is not None and len(per):
            pv = per.pivot(index="aspect", columns="method", values="f1").reset_index()
            cols = {"aspect": ("Аспект", str), **{m: (m, f) for m in per["method"].unique()}}
            sup = per.drop_duplicates("aspect").set_index("aspect")["support"]
            pv["support"] = pv["aspect"].map(sup)
            cols["support"] = ("Відгуків з аспектом (тест)", str)
            L += ["**Таблиця 3.2 – F1 по аспектах (тест)**", "", md(pv, cols), "", "![E2](../results/e2_f1_per_aspect.png)", ""]
        kw = read("e2_keyword_errors.csv")
        if kw is not None and len(kw):
            for m in kw["method"].unique():
                d = kw[(kw["method"] == m) & (kw["fp_reviews"] > 0)].head(8)
                if len(d):
                    L += [f"**Ключові слова з найбільшою кількістю хибних спрацювань – {m}**", "",
                          md(d, {"aspect": ("Аспект", str), "keyword": ("Ключ", str), "fp_reviews": ("Хибні", str), "tp_reviews": ("Правильні", str),
                                 "precision": ("Точність ключа", f)}), ""]

    over = read("e3_games_overview.csv")
    if over is not None and len(over):
        L += ["## 4. Експеримент E3 – порівняльна аналітика ігор", "",
              "Використано лише природну вибірку (найновіші відгуки). Текстовий класифікатор для кожної гри навчено **без** цієї гри (leave-one-game-out). "
              "Частка негативу за аспектом = відгуки з негативним вердиктом щодо аспекту / відгуки, що згадують аспект; ДІ – Вільсона; "
              "аспект вважається надійним від 30 згадок.", "",
              "**Таблиця 4.1 – Огляд ігор**", "",
              md(over, {"game": ("Гра", str), "reviews": ("Відгуків", str), "recommended_share": ("«Рекомендую»", lambda x: f(x, 3, True)),
                        "text_positive_share_of_classified": ("Класифікатор: позитив (з класифікованих)", lambda x: f(x, 3, True)),
                        "text_vs_recommendation_agreement": ("Збіг класифікатора з рекомендацією", lambda x: f(x, 3, True)),
                        "most_mentioned_aspect": ("Найчастіший аспект", str), "most_negative_reliable_aspect": ("Найбільш критикований (надійний)", str),
                        "most_positive_reliable_aspect": ("Найбільш схвалений (надійний)", str)}), ""]
        ga = read("e3_game_aspects.csv")
        if ga is not None and len(ga):
            pv = ga.assign(v=[f"{n:.0%} (n={m})" if r else f"n={m}*" for n, m, r in zip(ga["negative_share"], ga["mentions"], ga["reliable"])]) \
                .pivot(index="game", columns="aspect", values="v").reset_index().fillna("–")
            L += ["**Таблиця 4.2 – Частка негативу за аспектом (n – кількість відгуків зі згадкою; * – менше 30, ненадійно)**", "",
                  md(pv, {c: (c if c != "game" else "Гра", str) for c in pv.columns}), ""]
        chi = read("e3_chi2_tests.csv")
        if chi is not None and len(chi) and "p_value" in chi:
            L += ["**Таблиця 4.3 – Чи відрізняються ігри за часткою негативу (χ², поправка Гольма)**", "",
                  md(chi, {"aspect": ("Аспект", str), "games": ("Ігор", str), "chi2": ("χ²", lambda x: f(x, 2)), "dof": ("df", str),
                           "p_holm": ("p (Гольм)", lambda x: f"{x:.2g}"), "cramers_v": ("V Крамера", f),
                           "min_neg_share": ("мін. частка", lambda x: f(x, 3, True)), "max_neg_share": ("макс. частка", lambda x: f(x, 3, True))}), ""]
        L += ["![E3 heatmap](../results/e3_heatmap_negative_share.png)", "", "![E3 recommend vs text](../results/e3_recommend_vs_text.png)", ""]
    L += ["## 5. Обмеження, які стосуються цих чисел", "",
          "- `voted_up` – рекомендація автора, а не незалежна розмітка тональності тексту.",
          "- Аспектний аналіз – словниковий метод; E2 перевіряє лише виявлення аспектів, тональність аспектів перевіряється тільки на невеликій ручній вибірці (сторінка Annotation), якщо вона виконана.",
          "- Природна вибірка містить найновіші відгуки, тобто охоплює короткий період і може відображати поточні оновлення ігор.",
          "- Один жанр представлений однією-двома іграми, тому висновки «за жанрами» не робляться."]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
