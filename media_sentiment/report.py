"""PDF / CSV / JSON export. The PDF is multi-page, Unicode-capable (DejaVu Sans bundled with matplotlib) and carries metadata."""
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

LIMITATIONS = [
    "Predictions come from statistical text classifiers; reported shares are model outputs, not ground truth.",
    "Steam's recommend / not-recommend flag is a proxy for sentiment and can disagree with the review text.",
    "Aspect analysis is a keyword-and-lexicon baseline, not a trained contextual ABSA model; it can miss implicit aspects and sarcasm.",
    "Models are English-only and unvalidated for other languages.",
    "Confidence values are only interpretable when calibration error is low (see model card).",
]


def _font() -> tuple[str, str]:
    try:
        base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(base / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(base / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
        return "DejaVu", "DejaVu-Bold"
    except Exception:  # noqa: BLE001  font files missing -> fall back to built-in Helvetica (no Cyrillic)
        return "Helvetica", "Helvetica-Bold"


def _chart(fig) -> Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=15 * cm, height=6.5 * cm, kind="proportional")


def sentiment_chart(kpis: dict, classes: list[str]):
    labels = classes + ["Uncertain", "Unsupported"]
    vals = [kpis.get(f"n_{c.lower()}", 0) for c in classes] + [kpis["n_uncertain"], kpis["n_unsupported"]]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(labels, vals, color=["#2a7f62" if l == "Positive" else "#b5483a" if l == "Negative" else "#8a8a8a" for l in labels])
    ax.set_ylabel("Number of reviews")
    ax.set_title("Predicted sentiment distribution")
    return _chart(fig)


def aspect_chart(stats: pd.DataFrame):
    s = stats.sort_values("mentions").tail(10)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(s["aspect"], s["positive_share"] * 100, color="#2a7f62", label="Positive")
    ax.barh(s["aspect"], s["negative_share"] * 100, left=s["positive_share"] * 100, color="#b5483a", label="Negative")
    ax.set_xlabel("% of aspect mentions (remainder neutral)")
    ax.set_title("Aspect sentiment (mentions only)")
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

    el = [P(title, h1), P(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}", small), Spacer(1, 8), P("1. Data and model", h2)]
    syn = model_meta.get("dataset", {}).get("kind") == "synthetic_fixture"
    el.append(table([["Item", "Value"],
        ["Dataset", f"{dataset['name']} ({dataset['dataset_id']})"], ["Source", dataset["source"]],
        ["Product", f"{dataset.get('product_name') or '-'} (id {dataset.get('product_id') or '-'})"],
        ["Media category", dataset.get("media_category") or "-"], ["Analysis run", run["run_id"]],
        ["Model", f"{model_meta['name']} - version {model_meta['model_id']}"],
        ["Abstention threshold", f"{run.get('threshold')}"], ["Aspect profile / scorer", f"{run.get('aspect_profile')} / {run.get('scorer')}"],
        ["Active filters", json.dumps(filters, default=str) if filters else "none"],
        ["Reviews analysed", f"{kpis['n_reviews']:,} ({kpis['n_classified']:,} classified)"]], [4.5 * cm, 12 * cm]))
    if syn:
        el.append(P("WARNING: this model was trained on a synthetic development fixture. Its metrics are not evidence of real-world accuracy.", body))
    el += [P("2. Sentiment results", h2), sentiment_chart(kpis, classes)]
    rows = [["Metric", "Value"]]
    for c in classes:
        lo, hi = kpis[f"{c.lower()}_share_ci95"]
        rows.append([f"{c} share (of classified)", f"{kpis[f'{c.lower()}_share']:.1%} (95% CI {lo:.1%}-{hi:.1%})"])
    rows += [["Uncertain share (of all)", f"{kpis['uncertain_share']:.1%}"], ["Unsupported inputs", str(kpis["n_unsupported"])]]
    if kpis.get("label_agreement"):
        la = kpis["label_agreement"]
        rows.append(["Agreement with supplied labels", f"{la['accuracy']:.1%} on {la['n']} reviews (proxy labels may be imperfect)"])
    el.append(table(rows, [6 * cm, 10.5 * cm]))
    if trend_df is not None and len(trend_df):
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.plot(trend_df["period"], trend_df["negative_share"] * 100, marker="o", color="#b5483a")
        ax.set_ylabel("% negative"); ax.set_title("Negative share over time (review publication dates)")
        fig.autofmt_xdate()
        el.append(_chart(fig))
    el.append(P("3. Aspect-level findings (keyword baseline)", h2))
    if len(stats):
        el.append(aspect_chart(stats))
        el.append(table([["Aspect", "Mentions", "Coverage", "% pos", "% neg", "Reliable (n>=30)"]] +
                        [[r.aspect, int(r.mentions), f"{r.coverage:.1%}", f"{r.positive_share:.0%}", f"{r.negative_share:.0%}",
                          "yes" if r.reliable else "NO - too few"] for r in stats.itertuples()]))
        for asp, ex in (excerpts or {}).items():
            for e in ex[:2]:
                el.append(P(f"[{asp}] \"{e}\"", small))
    else:
        el.append(P("No aspect mentions were recorded for this run.", body))
    el += [PageBreak(), P("4. Preliminary assessment", h2), P(assessment.headline, ParagraphStyle("hl", parent=body, fontName=fb, fontSize=11))]
    el += [P("Basis:", body)] + [P(f"• {b}", body) for b in assessment.basis]
    el += [Spacer(1, 4), P("Evidence-linked suggestions:", body)] + [P(f"{i}. {r}", body) for i, r in enumerate(assessment.recommendations, 1)]
    el += [P(f"⚠ {w}", small) for w in assessment.warnings]
    el += [P("5. Methodological limitations", h2)] + [P(f"• {l}", body) for l in LIMITATIONS]
    m = model_meta.get("metrics", {})
    if m and not syn:
        el += [P("6. Model card (held-out test split)", h2),
               P(f"Accuracy {m['accuracy']:.3f} (95% CI {m['accuracy_ci95'][0]:.3f}-{m['accuracy_ci95'][1]:.3f}), macro-F1 {m['macro_f1']:.3f}, "
                 f"n_test={m['n_eval']}; dataset: {model_meta['dataset'].get('name')} fingerprint {model_meta['dataset'].get('fingerprint')}.", body)]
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
