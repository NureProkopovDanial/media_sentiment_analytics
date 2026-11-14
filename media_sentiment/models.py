"""Model training, benchmarking, persistence (registry) and inference.

All classical models are scikit-learn Pipelines (TF-IDF -> classifier) fitted on the TRAIN split only. Validation is
used for choosing the abstention threshold; the TEST split is touched exactly once, for the reported metrics.
"""
from __future__ import annotations

import json
import pickle
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import __version__
from .config import get_logger, get_settings
from .preprocessing import DEFAULT_CONFIG, OK, STATUS_MESSAGES, UNKNOWN_VOCAB, assess_text, clean_text

log = get_logger("models")
UNCERTAIN = "Uncertain"
UNSUPPORTED = "Unsupported"


def _prep(text: str) -> str:  # module-level so pipelines pickle
    return clean_text(text, DEFAULT_CONFIG)


def _tfidf(params: dict) -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=_prep, tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=tuple(params.get("ngram_range", (1, 2))), min_df=params.get("min_df", 2),
                           max_features=params.get("max_features", 50_000), sublinear_tf=True)


def build_pipeline(kind: str, params: dict | None = None, seed: int = 42) -> Pipeline:
    p = params or {}
    if kind == "logreg":
        clf = LogisticRegression(C=p.get("C", 4.0), max_iter=2000, random_state=seed)
    elif kind == "nb":
        clf = MultinomialNB(alpha=p.get("alpha", 0.5))
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=p.get("n_estimators", 300), n_jobs=-1, random_state=seed)
    elif kind == "svm_cal":
        clf = CalibratedClassifierCV(LinearSVC(C=p.get("C", 0.5), random_state=seed), cv=3, method="sigmoid")
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return Pipeline([("tfidf", _tfidf(p)), ("clf", clf)])


MODEL_KINDS = {
    "logreg": "Logistic Regression (TF-IDF)",
    "nb": "Multinomial Naive Bayes (TF-IDF)",
    "rf": "Random Forest (TF-IDF)",
    "svm_cal": "Calibrated Linear SVM (TF-IDF)",
}


# ----------------------------------------------------------------------------- metrics
def expected_calibration_error(y_true_bin: np.ndarray, p_pos: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p_pos, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true_bin[m].mean() - p_pos[m].mean())
    return float(ece)


def bootstrap_ci(y_true, y_pred, fn, n: int = 500, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(fn(y_true[i], y_pred[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compute_metrics(y_true, y_pred, proba: np.ndarray, classes: list[str], seed: int = 42) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m: dict = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "classes": classes,
        "classification_report": classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0),
        "n_eval": int(len(y_true)),
    }
    m["accuracy_ci95"] = bootstrap_ci(y_true, y_pred, accuracy_score, seed=seed)
    m["macro_f1_ci95"] = bootstrap_ci(y_true, y_pred, lambda a, b: f1_score(a, b, average="macro", zero_division=0), seed=seed)
    if len(classes) == 2 and "Positive" in classes:
        pos_i = classes.index("Positive")
        yb = (y_true == "Positive").astype(int)
        pp = proba[:, pos_i]
        m["precision_pos"] = float(precision_score(y_true, y_pred, pos_label="Positive", zero_division=0))
        m["recall_pos"] = float(recall_score(y_true, y_pred, pos_label="Positive", zero_division=0))
        m["f1_pos"] = float(f1_score(y_true, y_pred, pos_label="Positive", zero_division=0))
        if yb.min() != yb.max():
            m["roc_auc"] = float(roc_auc_score(yb, pp))
            m["avg_precision"] = float(average_precision_score(yb, pp))
        m["brier"] = float(brier_score_loss(yb, pp))
        m["ece"] = expected_calibration_error(yb, pp)
    elif len(classes) > 2:
        try:
            m["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, proba, multi_class="ovr", labels=classes))
        except ValueError:
            pass
    return m


def choose_abstention_threshold(proba: np.ndarray, y_true, classes: list[str], min_coverage: float = 0.8) -> float:
    """Per-model confidence threshold chosen on VALIDATION data: the lowest threshold in a grid at which accuracy on
    covered items is maximal subject to >= `min_coverage` coverage. Falls back to 0.5 (no abstention) if nothing helps."""
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    y_true = np.asarray(y_true)
    best_t, best_acc = 0.5, (pred == y_true).mean()
    for t in np.arange(0.55, 0.96, 0.05):
        cov = conf >= t
        if cov.mean() < min_coverage:
            break
        acc = (pred[cov] == y_true[cov]).mean()
        if acc > best_acc + 0.005:
            best_t, best_acc = float(round(t, 2)), acc
    return float(best_t)


# ----------------------------------------------------------------------------- training / registry
def _split_xy(df: pd.DataFrame):
    return df["text"].astype(str).tolist(), df["label"].astype(str).to_numpy()


def train_and_evaluate(kind: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, *,
                       dataset_info: dict, params: dict | None = None, cv_folds: int = 5,
                       seed: int | None = None, save: bool = True) -> dict:
    """Fit on train, pick abstention threshold on val, evaluate once on test, optionally persist. Returns metadata."""
    seed = get_settings().random_state if seed is None else seed
    x_tr, y_tr = _split_xy(train)
    x_va, y_va = _split_xy(val)
    x_te, y_te = _split_xy(test)
    pipe = build_pipeline(kind, params, seed)
    t0 = time.perf_counter()
    pipe.fit(x_tr, y_tr)
    train_s = time.perf_counter() - t0
    classes = list(pipe.classes_)

    thr = 0.5
    if len(x_va) >= 20:
        thr = choose_abstention_threshold(pipe.predict_proba(x_va), y_va, classes)

    t0 = time.perf_counter()
    proba = pipe.predict_proba(x_te)
    infer_s = time.perf_counter() - t0
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    metrics = compute_metrics(y_te, pred, proba, classes, seed)
    conf = proba.max(axis=1)
    covered = conf >= thr
    metrics["abstention"] = {"threshold": thr, "coverage": float(covered.mean()),
                             "accuracy_on_covered": float((pred[covered] == y_te[covered]).mean()) if covered.any() else None}
    metrics["train_seconds"] = round(train_s, 3)
    metrics["inference_ms_per_1000"] = round(infer_s / max(len(x_te), 1) * 1000 * 1000, 2)
    metrics["model_size_bytes"] = len(pickle.dumps(pipe))
    cv = None
    if cv_folds and len(x_tr) >= cv_folds * 4:
        skf = StratifiedKFold(cv_folds, shuffle=True, random_state=seed)
        scores = cross_val_score(build_pipeline(kind, params, seed), x_tr, y_tr, cv=skf, scoring="f1_macro")
        cv = {"folds": cv_folds, "macro_f1_mean": float(scores.mean()), "macro_f1_std": float(scores.std()),
              "scope": "train split only (no test data used)"}
    model_id = f"{kind}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    meta = {
        "model_id": model_id, "kind": kind, "name": MODEL_KINDS[kind], "version": model_id,
        "created_at": datetime.now(timezone.utc).isoformat(), "classes": classes, "params": params or {},
        "seed": seed, "abstain_threshold": thr, "dataset": dataset_info, "metrics": metrics, "cross_validation": cv,
        "has_neutral_class": "Neutral" in classes,
        "versions": {"sklearn": sklearn.__version__, "app": __version__},
        "calibration_note": ("ECE %.3f on test split" % metrics["ece"]) if "ece" in metrics else "n/a",
    }
    if save:
        save_model(pipe, meta)
    log.info("trained %s acc=%.3f macroF1=%.3f n_test=%d", model_id, metrics["accuracy"], metrics["macro_f1"], len(x_te))
    return meta


def save_model(pipe: Pipeline, meta: dict, models_dir: Path | None = None) -> Path:
    root = (models_dir or get_settings().models_dir) / meta["model_id"]
    root.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, root / "model.joblib")
    (root / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return root


_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _model_roots(models_dir: Path | None) -> list[tuple[Path, str]]:
    if models_dir is not None:
        return [(models_dir, "user")]
    s = get_settings()
    roots = [(s.models_dir, "user")]
    if s.demo_models_dir != s.models_dir:
        roots.append((s.demo_models_dir, "demo"))
    return roots


def list_models(models_dir: Path | None = None) -> list[dict]:
    """Models from the user's registry plus (when no directory is given) the read-only demo bundle.
    Each metadata dict gets `_origin` = 'user' | 'demo'."""
    out = []
    for root, origin in _model_roots(models_dir):
        if root.exists():
            for p in sorted(root.glob("*/meta.json")):
                try:
                    out.append({**json.loads(p.read_text(encoding="utf-8")), "_origin": origin})
                except (OSError, json.JSONDecodeError) as exc:
                    log.warning("skipping unreadable model metadata %s: %s", p.name, exc)
    return sorted(out, key=lambda m: (m["_origin"] != "demo", m.get("created_at", "")), reverse=True)


class ModelLoadError(RuntimeError):
    pass


def load_model(model_id: str, models_dir: Path | None = None) -> tuple[Pipeline, dict]:
    if not _SAFE_ID.match(model_id):
        raise ModelLoadError("Invalid model id.")
    root = next((r / model_id for r, _ in _model_roots(models_dir) if (r / model_id / "meta.json").exists()),
                _model_roots(models_dir)[0][0] / model_id)
    try:
        pipe = joblib.load(root / "model.joblib")
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, EOFError, pickle.UnpicklingError, AttributeError, ModuleNotFoundError) as exc:
        raise ModelLoadError(f"Could not load model '{model_id}': {exc}") from exc
    if meta.get("versions", {}).get("sklearn") != sklearn.__version__:
        log.warning("model %s was trained with sklearn %s; running %s", model_id, meta["versions"].get("sklearn"), sklearn.__version__)
    return pipe, meta


def delete_model(model_id: str, models_dir: Path | None = None) -> None:
    import shutil
    if not _SAFE_ID.match(model_id):
        raise ModelLoadError("Invalid model id.")
    shutil.rmtree((models_dir or get_settings().models_dir) / model_id, ignore_errors=True)   # demo bundle is never deleted


# ----------------------------------------------------------------------------- inference
@dataclass
class Predictor:
    pipe: Pipeline
    meta: dict
    threshold: float | None = None   # override of the stored per-model threshold

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def version(self) -> str:
        return self.meta["model_id"]

    @property
    def classes(self) -> list[str]:
        return list(self.pipe.classes_)

    @property
    def is_synthetic(self) -> bool:
        return self.meta.get("dataset", {}).get("kind") == "synthetic_fixture"

    def predict(self, texts: list[str]) -> pd.DataFrame:
        """Return one row per input: status, label, confidence, per-class probabilities.

        label is one of the model's classes, `Uncertain` (confidence below threshold) or `Unsupported`
        (input cannot be processed). A binary model never emits `Neutral`.
        """
        thr = self.threshold if self.threshold is not None else self.meta.get("abstain_threshold", 0.5)
        n = len(texts)
        status = [assess_text(t) for t in texts]
        ok_idx = [i for i, s in enumerate(status) if s == OK]
        label = [UNSUPPORTED] * n
        conf = [np.nan] * n
        probs = np.full((n, len(self.classes)), np.nan)
        if ok_idx:
            ok_texts = [str(texts[i]) for i in ok_idx]
            vecs = self.pipe.named_steps["tfidf"].transform(ok_texts)
            known = np.asarray(vecs.getnnz(axis=1)).ravel() > 0
            for j, i in enumerate(ok_idx):
                if not known[j]:
                    status[i] = UNKNOWN_VOCAB
            if known.any():
                p = self.pipe.named_steps["clf"].predict_proba(vecs[known])
                kidx = [ok_idx[j] for j in np.where(known)[0]]
                for row, i in zip(p, kidx):
                    probs[i] = row
                    c = float(row.max())
                    conf[i] = c
                    label[i] = self.classes[int(row.argmax())] if c >= thr else UNCERTAIN
        out = pd.DataFrame({"status": status, "label": label, "confidence": conf})
        for k, c in enumerate(self.classes):
            out[f"p_{c.lower()}"] = probs[:, k]
        out["status_message"] = out["status"].map(STATUS_MESSAGES)
        return out
