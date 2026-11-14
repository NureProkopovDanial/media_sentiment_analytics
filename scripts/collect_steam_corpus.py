#!/usr/bin/env python3
"""Collect the Steam research corpus (E1/E3) through the official GetAppReviews/v1 API.

For every game in config/corpus_games.json three bounded samples are fetched (newest first):
  natural   - all recommendation types, `natural_per_game` reviews     -> used for game comparison (E3)
  balanced  - `balanced_per_class` recommended + not-recommended       -> added so E1 has enough negative examples
Reviews present in several samples are stored once with flags. Author steamids are never read; review ids are
pseudonymised. Raw text stays in data/steam_corpus/ (git-ignored) - do NOT publish it.

    python scripts/collect_steam_corpus.py                 # resumes: games already fetched are skipped
    python scripts/collect_steam_corpus.py --refresh       # fetch everything again
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from media_sentiment import steam as S  # noqa: E402

OUT = ROOT / "data" / "steam_corpus"


def fetch_game(g: dict, cfg: dict, key: str | None, pause: float) -> tuple[pd.DataFrame, dict]:
    lang = cfg.get("language", "english")
    plan = [("natural", "all", int(cfg.get("natural_per_game", 500))),
            ("balanced_pos", "positive", int(cfg.get("balanced_per_class", 400))),
            ("balanced_neg", "negative", int(cfg.get("balanced_per_class", 400)))]
    frames, meta = [], {"app_id": g["app_id"], "game": g["game"], "samples": {}}
    for sample, rtype, n in plan:
        print(f"  {g['game']}: {sample} (up to {n})", flush=True)
        res = S.fetch_reviews(str(g["app_id"]), max_reviews=n, review_type=rtype, language=lang, filter_name="recent",
                              api_key=key, pause_s=pause,
                              progress=lambda a, b: print(f"\r    {a}/{b}", end="", flush=True))
        print()
        meta["samples"][sample] = {"requested": n, "received": len(res.df), "pages": res.pages, "stopped": res.stopped_reason,
                                   "total_matching": res.total_matching, "params": res.params}
        if res.query_summary and "query_summary" not in meta:
            meta["query_summary"] = res.query_summary
        if len(res.df):
            frames.append(res.df.assign(sample=sample))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return df, meta
    flags = df.groupby("review_id")["sample"].agg(set)
    df = df.drop_duplicates("review_id").drop(columns="sample").set_index("review_id")
    df["sample_natural"] = flags.map(lambda s: "natural" in s)
    df["sample_balanced"] = flags.map(lambda s: bool(s & {"balanced_pos", "balanced_neg"}))
    df = df.reset_index()
    df = S.pseudonymise_ids(df, g["app_id"])
    df.insert(0, "genre", g.get("genre"))
    df.insert(0, "game", g["game"])
    df.insert(0, "app_id", g["app_id"])
    return df, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "corpus_games.json"))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between page requests (be polite to Steam)")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    import os
    key = os.environ.get("STEAM_API_KEY") or None
    (OUT / "games").mkdir(parents=True, exist_ok=True)
    manifest = {"source": "Steam Web API IUserReviewsService/GetAppReviews/v1", "endpoint": S.ENDPOINT,
                "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": cfg,
                "api_key_used": bool(key), "privacy": "author steamid not collected; review ids pseudonymised (sha1, app-salted)",
                "games": []}
    failures = []
    for g in cfg["games"]:
        path = OUT / "games" / f"{g['app_id']}.csv.gz"
        mpath = OUT / "games" / f"{g['app_id']}.json"
        if path.exists() and mpath.exists() and not a.refresh:
            print(f"- {g['game']}: already collected, skipping (use --refresh to re-fetch)")
            manifest["games"].append(json.loads(mpath.read_text(encoding="utf-8")))
            continue
        print(f"- {g['game']} (app {g['app_id']})")
        try:
            df, meta = fetch_game(g, cfg, key, a.pause)
        except S.SteamError as exc:
            print(f"  FAILED: {exc}")
            failures.append({"game": g["game"], "error": str(exc)})
            continue
        meta["collected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta["rows"] = len(df)
        df.to_csv(path, index=False, compression="gzip")
        mpath.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        manifest["games"].append(meta)
        time.sleep(a.pause)
    parts = [pd.read_csv(OUT / "games" / f"{g['app_id']}.csv.gz") for g in cfg["games"]
             if (OUT / "games" / f"{g['app_id']}.csv.gz").exists()]
    if not parts:
        print("No data collected.", file=sys.stderr)
        return 2
    corpus = pd.concat(parts, ignore_index=True)
    corpus.to_csv(OUT / "corpus.csv.gz", index=False, compression="gzip")
    manifest["failures"] = failures
    manifest["rows_total"] = len(corpus)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"\nCorpus: {len(corpus):,} reviews from {corpus['game'].nunique()} games -> {OUT / 'corpus.csv.gz'}")
    if failures:
        print(f"WARNING: {len(failures)} game(s) failed: {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
