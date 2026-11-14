#!/usr/bin/env python3
"""Convert an already-downloaded, extracted Stanford 'aclImdb' folder (train/{pos,neg}, test/{pos,neg}) to a CSV.

This script does NOT download anything. Check the dataset's terms yourself before use.
    python scripts/prepare_imdb.py --root aclImdb --out imdb.csv [--limit-per-class 5000]
"""
import argparse
import csv
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-per-class", type=int, default=0)
    a = ap.parse_args(argv)
    root = Path(a.root)
    rows = []
    for split in ("train", "test"):
        for lab, name in (("Positive", "pos"), ("Negative", "neg")):
            files = sorted((root / split / name).glob("*.txt"))
            if a.limit_per_class:
                files = files[: a.limit_per_class]
            for f in files:
                rows.append({"review_id": f"{split}_{name}_{f.stem}", "review": f.read_text(encoding="utf-8", errors="replace"), "sentiment": lab})
    if not rows:
        raise SystemExit(f"No review files found under {root}. Expected {root}/train/pos etc.")
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["review_id", "review", "sentiment"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
