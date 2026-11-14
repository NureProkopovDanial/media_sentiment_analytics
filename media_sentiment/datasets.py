"""Dataset import, validation, label normalisation, de-duplication, splitting and leakage checks."""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from .config import get_logger, get_settings
from .preprocessing import OK, assess_text, guess_language, normalised_key

log = get_logger("datasets")

ENCODINGS = ("utf-8-sig", "utf-8", "cp1251", "cp1250", "cp1252", "latin-1")
POS_LABELS = {"positive", "pos", "1", "true", "recommended", "yes", "p", "+", "+1", "1.0", "good"}
NEG_LABELS = {"negative", "neg", "0", "false", "not recommended", "not_recommended", "no", "n", "-", "-1", "0.0", "bad"}
NEU_LABELS = {"neutral", "neu", "mixed"}

COLUMN_HINTS = {
    "text": ["review", "text", "review_text", "content", "comment", "body", "sentence"],
    "label": ["sentiment", "label", "voted_up", "recommended", "is_recommended", "target", "class", "polarity"],
    "published_at": ["timestamp_created", "date", "created", "published_at", "timestamp", "review_date", "time"],
    "review_id": ["recommendationid", "review_id", "id", "reviewid"],
    "playtime_hours": ["playtime_hours", "playtime", "hours", "playtime_forever", "author_playtime_forever"],
    "votes_helpful": ["votes_up", "votes_helpful", "helpful", "helpful_votes"],
    "language": ["language", "lang"],
}


class DatasetError(ValueError):
    """User-facing dataset problem (bad file, missing columns, ...)."""


def read_table(raw: bytes, filename: str) -> pd.DataFrame:
    """Parse CSV/TSV/JSON/JSONL bytes safely (never executes content). Enforces size and row limits."""
    s = get_settings()
    if len(raw) > s.max_upload_mb * 1024 * 1024:
        raise DatasetError(f"File is larger than the {s.max_upload_mb} MB limit.")
    name = filename.lower()
    if not name.endswith((".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson")):
        raise DatasetError("Unsupported file format. Use CSV, TSV, JSON or JSONL.")
    last_err: Exception | None = None
    for enc in ENCODINGS:
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        try:
            if name.endswith((".jsonl", ".ndjson")):
                df = pd.read_json(io.StringIO(text), lines=True)
            elif name.endswith(".json"):
                data = json.loads(text)
                if isinstance(data, dict):
                    data = next((v for v in data.values() if isinstance(v, list)), [data])
                df = pd.json_normalize(data)
            else:
                sep = "\t" if name.endswith(".tsv") else None
                df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", nrows=s.max_rows + 1)
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DatasetError(f"Could not parse the file: {exc}") from exc
        if df.empty:
            raise DatasetError("The file contains no rows.")
        if len(df) > s.max_rows:
            raise DatasetError(f"File has more than the configured maximum of {s.max_rows:,} rows.")
        return df
    raise DatasetError(f"Could not decode the file with any supported encoding ({last_err}).")


def suggest_mapping(df: pd.DataFrame) -> dict[str, str | None]:
    lower = {c.lower().strip(): c for c in df.columns}
    out: dict[str, str | None] = {}
    for field_name, hints in COLUMN_HINTS.items():
        out[field_name] = next((lower[h] for h in hints if h in lower), None)
    return out


def normalise_label(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    v = str(value).strip().lower()
    if v in POS_LABELS:
        return "Positive"
    if v in NEG_LABELS:
        return "Negative"
    if v in NEU_LABELS:
        return "Neutral"
    return None


def _to_datetime(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() > 0.8:
        unit = "ms" if num.dropna().median() > 1e11 else "s"
        return pd.to_datetime(num, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


@dataclass
class PreparedDataset:
    df: pd.DataFrame
    summary: dict
    warnings: list[str] = field(default_factory=list)


def prepare_dataset(df: pd.DataFrame, mapping: dict[str, str | None], *, drop_duplicates: bool = True) -> PreparedDataset:
    """Validate and normalise a raw frame into the canonical schema:
    review_id, text, label (Positive/Negative/Neutral/None), published_at, playtime_hours, votes_helpful, language_guess.
    """
    text_col = mapping.get("text")
    if not text_col or text_col not in df.columns:
        raise DatasetError(f"Review-text column not found. Available columns: {list(df.columns)}")
    s = get_settings()
    warnings: list[str] = []
    out = pd.DataFrame(index=df.index)
    out["text"] = df[text_col]
    n_raw = len(out)
    missing = out["text"].isna() | (out["text"].astype(str).str.strip() == "")
    out["text"] = out["text"].astype("string")
    out["status"] = [assess_text(t) if not pd.isna(t) else "empty" for t in out["text"]]
    out["truncated"] = out["text"].str.len().fillna(0) > s.max_text_chars

    label_col = mapping.get("label")
    invalid_labels = 0
    if label_col and label_col in df.columns:
        out["label"] = df[label_col].map(normalise_label)
        invalid_labels = int((out["label"].isna() & df[label_col].notna()).sum())
        if invalid_labels:
            warnings.append(f"{invalid_labels} rows have unrecognised label values and were treated as unlabeled.")
    else:
        out["label"] = None

    def opt(name: str, default=None):
        col = mapping.get(name)
        return df[col] if col and col in df.columns else pd.Series(default, index=df.index)

    out["published_at"] = _to_datetime(opt("published_at")) if mapping.get("published_at") else pd.NaT
    pt = pd.to_numeric(opt("playtime_hours"), errors="coerce")
    if mapping.get("playtime_hours") and "forever" in str(mapping["playtime_hours"]).lower() and pt.notna().any():
        pt = pt / 60.0
    out["playtime_hours"] = pt
    out["votes_helpful"] = pd.to_numeric(opt("votes_helpful"), errors="coerce")
    ids = opt("review_id")
    out["review_id"] = ids.astype("string") if mapping.get("review_id") else pd.Series(
        [f"row{i}" for i in range(len(out))], index=out.index, dtype="string")
    out["language_guess"] = [guess_language(t) if st == OK else "unknown" for t, st in zip(out["text"], out["status"])]

    key = out["text"].map(normalised_key)
    dup_mask = key.duplicated(keep="first") & ~missing & (key != "")
    n_dups = int(dup_mask.sum())
    out["_key"] = key
    keep = ~missing
    if drop_duplicates:
        keep &= ~dup_mask
    out = out[keep].reset_index(drop=True)

    n_unproc = int((out["status"] != OK).sum())
    langs = out["language_guess"].value_counts().to_dict()
    non_en = sum(v for k, v in langs.items() if k not in ("en", "unknown"))
    if non_en / max(len(out), 1) > 0.2:
        warnings.append("More than 20% of reviews do not look English; the bundled models are English-only (unvalidated elsewhere).")
    if int(out["truncated"].sum()):
        warnings.append(f"{int(out['truncated'].sum())} reviews exceed {s.max_text_chars} characters and will be truncated for inference.")
    ts_ok = bool(out["published_at"].notna().any()) if "published_at" in out else False
    summary = {
        "rows_raw": n_raw,
        "rows_kept": len(out),
        "missing_reviews": int(missing.sum()),
        "duplicate_reviews": n_dups,
        "duplicates_dropped": bool(drop_duplicates),
        "unprocessable_rows": n_unproc,
        "avg_text_chars": float(out["text"].str.len().mean()) if len(out) else 0.0,
        "median_text_chars": float(out["text"].str.len().median()) if len(out) else 0.0,
        "label_distribution": out["label"].value_counts(dropna=True).to_dict(),
        "labeled_rows": int(out["label"].notna().sum()),
        "invalid_labels": invalid_labels,
        "language_guess_distribution": langs,
        "has_timestamps": ts_ok,
        "date_min": str(out["published_at"].min()) if ts_ok else None,
        "date_max": str(out["published_at"].max()) if ts_ok else None,
        "fingerprint": fingerprint(out),
    }
    if len(out) == 0:
        raise DatasetError("No valid reviews remain after removing empty rows.")
    return PreparedDataset(out.drop(columns=["_key"]), summary, warnings)


def fingerprint(df: pd.DataFrame) -> str:
    """Order-independent content hash (text + label) used for dataset versioning."""
    h = hashlib.sha256()
    rows = sorted(f"{t}\x1f{l}" for t, l in zip(df["text"].astype(str), df["label"].astype(str)))
    for r in rows:
        h.update(r.encode("utf-8", "ignore"))
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- splitting & leakage
def near_duplicate_pairs(train_texts: list[str], test_texts: list[str], threshold: float = 0.9,
                         max_items: int = 30_000, chunk: int = 2000) -> int:
    """Count test items having a train item with word TF-IDF cosine >= threshold (leakage indicator)."""
    if not train_texts or not test_texts:
        return 0
    if len(train_texts) > max_items or len(test_texts) > max_items:
        raise DatasetError("Near-duplicate check skipped: dataset too large for the brute-force implementation.")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    a = vec.fit_transform(train_texts)
    b = vec.transform(test_texts)
    count = 0
    for i in range(0, b.shape[0], chunk):
        sims = b[i:i + chunk] @ a.T
        count += int((sims.max(axis=1).toarray().ravel() >= threshold).sum())
    return count


def make_splits(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15, seed: int | None = None,
                near_dup_threshold: float = 0.9) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Stratified train/val/test split on labeled, processable rows. Exact duplicates are removed from val/test
    if they appear in train (should not occur after dedup, but guarded); near-duplicate leakage is measured and reported."""
    seed = get_settings().random_state if seed is None else seed
    lab = df[(df["label"].notna()) & (df["status"] == OK)].copy()
    if lab["label"].nunique() < 2:
        raise DatasetError("Need at least two label classes to train and evaluate a model.")
    if lab["label"].value_counts().min() < 10:
        raise DatasetError("Each class needs at least 10 labeled reviews for a train/validation/test split.")
    rest, test = train_test_split(lab, test_size=test_size, random_state=seed, stratify=lab["label"])
    train, val = train_test_split(rest, test_size=val_size / (1 - test_size), random_state=seed, stratify=rest["label"])
    keys = set(train["text"].map(normalised_key))
    val = val[~val["text"].map(normalised_key).isin(keys)]
    test = test[~test["text"].map(normalised_key).isin(keys)]
    report = {"n_train": len(train), "n_val": len(val), "n_test": len(test), "seed": seed}
    try:
        report["near_duplicates_test_vs_train"] = near_duplicate_pairs(train["text"].tolist(), test["text"].tolist(), near_dup_threshold)
        report["near_duplicates_val_vs_train"] = near_duplicate_pairs(train["text"].tolist(), val["text"].tolist(), near_dup_threshold)
        report["near_dup_threshold"] = near_dup_threshold
    except DatasetError as exc:
        report["near_duplicate_check"] = str(exc)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), report
