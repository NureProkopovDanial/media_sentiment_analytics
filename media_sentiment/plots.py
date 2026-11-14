"""Matplotlib figures shared by the experiment scripts (saved as PNG for the thesis) and the Streamlit app."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import textwrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

POS, NEG, GREY, BLUE, ORANGE = "#2a7f62", "#b5483a", "#8a8a8a", "#3b6ea8", "#d08c2f"


def e1_model_comparison(summary: pd.DataFrame, metric: str = "macro_f1"):
    s = summary.copy()
    models = list(dict.fromkeys(s["model"]))
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for off, split, col, lab in ((-0.2, "random", BLUE, "Random stratified split (mean ± sd over seeds)"),
                                 (0.2, "logo", ORANGE, "Leave-one-game-out (mean ± sd over games)")):
        d = s[s["split"] == split].set_index("model").reindex(models)
        ax.bar(x + off, d[f"{metric}_mean"], 0.38, yerr=d[f"{metric}_std"].fillna(0), capsize=3, color=col, label=lab)
    ax.set_xticks(x, models, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    ax.set_title(f"E1: {metric.replace('_', ' ')} by model and evaluation scheme", fontsize=10)
    fig.tight_layout()
    return fig


def confusion_grid(cms: dict, names: dict, classes=("Negative", "Positive")):
    keys = list(cms)
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 2.6))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        cm = np.asarray(cms[k])
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "black")
        ax.set_xticks(range(len(classes)), [f"pred {c[:3]}" for c in classes], fontsize=7)
        ax.set_yticks(range(len(classes)), [f"true {c[:3]}" for c in classes], fontsize=7)
        ax.set_title(names.get(k, k), fontsize=8)
    fig.tight_layout()
    return fig


def e1_per_game(paired: pd.DataFrame, model: str = "logreg"):
    d = paired[paired["model"] == model].sort_values("logo")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.2))
    ax.scatter(d["random"], y, color=BLUE, label="random split (game's test items)", zorder=3)
    ax.scatter(d["logo"], y, color=ORANGE, label="leave-one-game-out", zorder=3)
    for yi, a, b in zip(y, d["random"], d["logo"]):
        ax.plot([a, b], [yi, yi], color=GREY, lw=1)
    ax.set_yticks(y, d["game"], fontsize=8)
    ax.set_xlabel("macro-F1")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"E1: per-game macro-F1 ({model})", fontsize=10)
    fig.tight_layout()
    return fig


def e2_per_aspect(per: pd.DataFrame):
    methods = list(dict.fromkeys(per["method"]))
    aspects = list(dict.fromkeys(per["aspect"]))
    x = np.arange(len(aspects))
    w = 0.8 / len(methods)
    cols = [GREY, BLUE, ORANGE, POS]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(methods):
        d = per[per["method"] == m].set_index("aspect").reindex(aspects)
        ax.bar(x - 0.4 + w * (i + 0.5), d["f1"], w, label=m, color=cols[i % len(cols)])
    ax.set_xticks(x, aspects)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (aspect presence)")
    ax.legend(fontsize=7)
    ax.set_title("E2: aspect detection F1 on the benchmark test split", fontsize=10)
    fig.tight_layout()
    return fig


def heatmap(mat: pd.DataFrame, title: str, fmt: str = "{:.0%}", cmap: str = "Reds", mask_note: str = "–", vmax=None):
    fig, ax = plt.subplots(figsize=(1.3 * mat.shape[1] + 2.5, 0.5 * mat.shape[0] + 1.6))
    vals = mat.to_numpy(dtype=float)
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=0, vmax=vmax if vmax is not None else np.nanmax(vals) if np.isfinite(vals).any() else 1)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, mask_note if np.isnan(v) else fmt.format(v), ha="center", va="center", fontsize=7)
    ax.set_xticks(range(mat.shape[1]), [textwrap.fill(str(c), 11) for c in mat.columns], fontsize=6.5, rotation=0)
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    return fig


def e3_recommend_vs_text(over: pd.DataFrame):
    d = over.sort_values("recommended_share")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.2))
    ax.errorbar(d["recommended_share"], y - 0.12, xerr=[d["recommended_share"] - d["recommended_ci_low"],
                                                         d["recommended_ci_high"] - d["recommended_share"]],
                fmt="o", color=POS, label="Steam recommendations (voted_up)", capsize=2)
    ax.errorbar(d["text_positive_share_of_classified"], y + 0.12,
                xerr=[d["text_positive_share_of_classified"] - d["text_positive_ci_low"],
                      d["text_positive_ci_high"] - d["text_positive_share_of_classified"]],
                fmt="s", color=BLUE, label="Text classifier: Positive (of classified)", capsize=2)
    ax.set_yticks(y, d["game"], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share (95% Wilson CI)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("E3: recommendation share vs text-classifier share", fontsize=10)
    fig.tight_layout()
    return fig


def save(fig, path) -> None:
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
