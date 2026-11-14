#!/usr/bin/env python3
"""Reproducible command-line benchmark: train/evaluate classifiers on a labelled file and persist models + experiment.

Example:
    python scripts/train.py --input reviews.csv --text-col review --label-col voted_up --models logreg nb rf svm_cal --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from media_sentiment import datasets as D  # noqa: E402
from media_sentiment import models as M  # noqa: E402
from media_sentiment.storage import Store  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--time-col", default=None)
    ap.add_argument("--source-note", default="", help="free-text provenance note (URL, licence, date) stored with the experiment")
    ap.add_argument("--models", nargs="+", default=list(M.MODEL_KINDS), choices=list(M.MODEL_KINDS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args(argv)
    path = Path(a.input)
    raw = D.read_table(path.read_bytes(), path.name)
    mapping = D.suggest_mapping(raw)
    for k, v in (("text", a.text_col), ("label", a.label_col), ("published_at", a.time_col)):
        if v:
            mapping[k] = v
    prep = D.prepare_dataset(raw, mapping)
    for w in prep.warnings:
        print("WARNING:", w, file=sys.stderr)
    tr, va, te, rep = D.make_splits(prep.df, test_size=a.test_size, seed=a.seed)
    info = {"kind": "real", "name": path.name, "source": "file_import", "fingerprint": prep.summary["fingerprint"],
            "split": rep, "note": a.source_note}
    results = [M.train_and_evaluate(k, tr, va, te, dataset_info=info, cv_folds=a.cv, seed=a.seed) for k in a.models]
    Store().save_experiment(f"cli:{path.name}:seed{a.seed}", {"dataset": info, "models": a.models, "seed": a.seed}, {m["model_id"]: m["metrics"] for m in results})
    print(f"dataset fingerprint {prep.summary['fingerprint']} | train {rep['n_train']} val {rep['n_val']} test {rep['n_test']} | "
          f"near-dups test/train: {rep.get('near_duplicates_test_vs_train')}")
    print(f"{'model':36s} {'acc':>6s} {'macroF1':>8s} {'AUC':>6s} {'ECE':>6s}")
    for m in results:
        x = m["metrics"]
        print(f"{m['name']:36s} {x['accuracy']:6.3f} {x['macro_f1']:8.3f} {x.get('roc_auc', float('nan')):6.3f} {x.get('ece', float('nan')):6.3f}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
