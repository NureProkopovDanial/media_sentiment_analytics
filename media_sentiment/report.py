from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402
from xml.sax.saxutils import escape  # noqa: E402

from .analytics import Assessment  # noqa: E402
from .ui.i18n import ASPECTS as ASPECT_UK, SENTIMENT as SENT_UK  # noqa: E402

LIMITATIONS = [
    "Прогнози отримано статистичними класифікаторами тексту; наведені частки — результат моделі, а не істина.",
    "Рекомендація Steam («рекомендую / не рекомендую») лише наближено відображає тональність і може не збігатися з текстом.",
    "Аспектний аналіз — словниковий метод, а не навчена контекстна модель ABSA; він може пропускати неявні згадки та сарказм.",
    "Моделі навчено лише на англійських відгуках; для інших мов якість не перевірялася.",
    "Значення впевненості коректно інтерпретувати лише за низької похибки калібрування (ECE).",
]



def _p(x, d: int = 0) -> str:
    """Відсоток у форматі інтерфейсу: 44,3 %."""
    try:
        return f"{float(x) * 100:.{d}f}".replace(".", ",") + " %"
    except (TypeError, ValueError):
        return "–"

def _font() -> tuple[str, str]:
    try:
        base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(base / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(base / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
        return "DejaVu", "DejaVu-Bold"
    except Exception:  # noqa: BLE001  без файлів шрифту – Helvetica без кирилиці
        return "Helvetica", "Helvetica-Bold"


def _chart(fig) -> Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=15 * cm, height=6.5 * cm, kind="proportional")


def sentiment_chart(kpis: dict, classes: list[str]):
    keys = classes + ["Uncertain", "Unsupported"]
    vals = [kpis.get(f"n_{c.lower()}", 0) for c in classes] + [kpis["n_uncertain"], kpis["n_unsupported"]]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar([SENT_UK.get(k, k) for k in keys], vals,
           color=["#2E9E6B" if k == "Positive" else "#E0524D" if k == "Negative" else "#F2A93B" if k == "Uncertain" else "#9AA5B8" for k in keys])
    ax.set_ylabel("Кількість відгуків")
    ax.set_title("Розподіл тональності (прогноз моделі)")
    return _chart(fig)


def aspect_chart(stats: pd.DataFrame):
    s = stats.sort_values("mentions").tail(10)
    names = [ASPECT_UK.get(a, a) for a in s["aspect"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(names, s["positive_share"] * 100, color="#2E9E6B", label="Позитивні")
    ax.barh(names, s["negative_share"] * 100, left=s["positive_share"] * 100, color="#E0524D", label="Негативні")
    ax.set_xlabel("% відгуків, що згадують аспект (решта — нейтральні)")
    ax.set_title("Тональність за аспектами")
    ax.legend(loc="lower right", fontsize=7)
    return _chart(fig)


def build_pdf(*, title: str, dataset: dict, run: dict, model_meta: dict, filters: dict, kpis: dict, classes: list[str],
              stats: pd.DataFrame, assessment: Assessment, excerpts: dict[str, list[str]] | None = None,
              trend_df: pd.DataFrame | None = None) -> bytes:
    f, fb = _font()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=f, fontSize=9.5, leading=13)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName=fb, fontSize=18)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName=fb, fontSize=12.5, spaceBefore=10)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    P = lambda t, st=body: Paragraph(escape(str(t)), st)  # noqa: E731

    def table(rows, widths=None):
        t = Table([[Paragraph(escape(str(c)), body) for c in r] for r in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef2")), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    el = [P(title, h1), P(f"Сформовано {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", small), Spacer(1, 8), P("1. Дані та модель", h2)]
    syn = model_meta.get("dataset", {}).get("kind") == "synthetic_fixture"
    el.append(table([["Параметр", "Значення"],
        ["Набір даних", f"{dataset['name']} ({dataset['dataset_id']})"], ["Джерело", dataset["source"]],
        ["Продукт", f"{dataset.get('product_name') or '-'} (id {dataset.get('product_id') or '-'})"],
        ["Категорія", dataset.get("media_category") or "-"], ["Запуск аналізу", run["run_id"]],
        ["Модель", f"{model_meta['name']} — версія {model_meta['model_id']}"],
        ["Поріг відмови", f"{run.get('threshold')}"], ["Профіль аспектів / рушій", f"{run.get('aspect_profile')} / {run.get('scorer')}"],
        ["Фільтри", json.dumps(filters, default=str, ensure_ascii=False) if filters else "немає"],
        ["Проаналізовано відгуків", f"{kpis['n_reviews']:,} (класифіковано {kpis['n_classified']:,})"]], [4.5 * cm, 12 * cm]))
    if syn:
        el.append(P("УВАГА: модель навчено на синтетичних даних для розробки; її метрики не свідчать про якість на реальних відгуках.", body))
    el += [P("2. Тональність відгуків", h2), sentiment_chart(kpis, classes)]
    rows = [["Показник", "Значення"]]
    for c in classes:
        lo, hi = kpis[f"{c.lower()}_share_ci95"]
        rows.append([f"{SENT_UK.get(c, c)}: частка серед класифікованих", f"{kpis[f'{c.lower()}_share']:.1%} (95 % ДІ {_p(lo, 1)}–{_p(hi, 1)})"])
    rows += [["Невизначені (від усіх)", f"{_p(kpis['uncertain_share'], 1)}"], ["Непридатні тексти", str(kpis["n_unsupported"])]]
    if kpis.get("label_agreement"):
        la = kpis["label_agreement"]
        rows.append(["Збіг із наданими мітками", f"{_p(la['accuracy'], 1)} на {la['n']} відгуках (мітки — лише наближення)"])
    el.append(table(rows, [6 * cm, 10.5 * cm]))
    if trend_df is not None and len(trend_df):
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.plot(trend_df["period"], trend_df["negative_share"] * 100, marker="o", color="#b5483a")
        ax.set_ylabel("% негативних"); ax.set_title("Частка негативних відгуків у часі")
        fig.autofmt_xdate()
        el.append(_chart(fig))
    el.append(P("3. Аспекти (словниковий метод)", h2))
    if len(stats):
        el.append(aspect_chart(stats))
        el.append(table([["Аспект", "Відгуків зі згадкою", "Охоплення", "% позит.", "% негат.", "Надійно (n ≥ 30)"]] +
                        [[ASPECT_UK.get(r.aspect, r.aspect), int(r.mentions), f"{_p(r.coverage, 1)}", f"{_p(r.positive_share, 0)}",
                          f"{_p(r.negative_share, 0)}", "так" if r.reliable else "ні — замало"] for r in stats.itertuples()]))
        for asp, ex in (excerpts or {}).items():
            for e in ex[:2]:
                el.append(P(f"[{ASPECT_UK.get(asp, asp)}] «{e}»", small))
    else:
        el.append(P("У цьому запуску не знайдено згадок аспектів.", body))
    el += [PageBreak(), P("4. Попередня оцінка", h2), P(assessment.headline, ParagraphStyle("hl", parent=body, fontName=fb, fontSize=11))]
    el += [P("Підстави:", body)] + [P(f"• {b}", body) for b in assessment.basis]
    el += [Spacer(1, 4), P("Рекомендації:", body)] + [P(f"{i}. {r}", body) for i, r in enumerate(assessment.recommendations, 1)]
    el += [P(f"⚠ {w}", small) for w in assessment.warnings]
    el += [P("5. Обмеження методики", h2)] + [P(f"• {l}", body) for l in LIMITATIONS]
    m = model_meta.get("metrics", {})
    if m and not syn:
        el += [P("6. Картка моделі (тестова вибірка)", h2),
               P(f"Accuracy {m['accuracy']:.3f} (95 % ДІ {m['accuracy_ci95'][0]:.3f}–{m['accuracy_ci95'][1]:.3f}), macro-F1 {m['macro_f1']:.3f}, "
                 f"тестових відгуків: {m['n_eval']}; набір даних: {model_meta['dataset'].get('name')}.", body)]
    buf = BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, topMargin=1.6 * cm, bottomMargin=1.6 * cm, title=title).build(el)
    return buf.getvalue()


def export_json(*, dataset: dict, run: dict, model_meta: dict, kpis: dict, stats: pd.DataFrame, assessment: Assessment,
                filters: dict) -> bytes:
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), "dataset": dataset, "run": run,
               "model": {k: model_meta.get(k) for k in ("model_id", "name", "classes", "params", "seed", "metrics", "dataset", "abstain_threshold")},
               "filters": filters, "kpis": kpis, "aspects": stats.to_dict("records"),
               "assessment": assessment.__dict__}
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def export_csv(df: pd.DataFrame, run: dict, model_meta: dict) -> bytes:
    out = df.copy()
    out.insert(0, "model_version", model_meta["model_id"])
    out.insert(0, "model_name", model_meta["name"])
    out.insert(0, "run_id", run["run_id"])
    return out.drop(columns=["probs_json"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
