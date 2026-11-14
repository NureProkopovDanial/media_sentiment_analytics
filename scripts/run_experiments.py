#!/usr/bin/env python3
"""Run the thesis experiments E1, E2, E3 and write tables / figures to results/ (and demo models to demo_models/).

Prerequisites:
  E1, E3: data/steam_corpus/corpus.csv.gz  (python scripts/collect_steam_corpus.py)
  E2:     downloaded automatically from Hugging Face (ilos-vigil/steam-review-aspect-dataset, CC BY 4.0) and cached in
          data/aspect_benchmark/

    python scripts/run_experiments.py             # everything (several minutes on a laptop)
    python scripts/run_experiments.py --quick     # one seed instead of three
    python scripts/run_experiments.py --only e2
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from media_sentiment import experiments as X  # noqa: E402
from media_sentiment import models as M  # noqa: E402
from media_sentiment import plots as P  # noqa: E402

RESULTS = ROOT / "results"
DEMO_MODELS = ROOT / "demo_models"
CORPUS = ROOT / "data" / "steam_corpus" / "corpus.csv.gz"
BENCH_DIR = ROOT / "data" / "aspect_benchmark"
ROWS_API = "https://datasets-server.huggingface.co/rows"
MAX_DEMO_MODEL_MB = 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RESULTS / name, index=False, encoding="utf-8")


def load_corpus() -> pd.DataFrame:
    if not CORPUS.exists():
        raise SystemExit(f"Corpus not found: {CORPUS}\nRun first:  python scripts/collect_steam_corpus.py")
    df = pd.read_csv(CORPUS)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    for c in ("sample_natural", "sample_balanced"):
        df[c] = df[c].astype(str).str.lower().isin(["true", "1"])
    return df


def download_benchmark(session: requests.Session | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    s = session or requests.Session()
    for split in ("train", "test"):
        # v2 cache: ASCII-escaped JSON, one object per "\n" line (v1 used splitlines(), which also splits on U+2028
        # and other separators that occur inside review texts -> broken JSON)
        cache = BENCH_DIR / f"{split}.v2.jsonl"
        if not cache.exists():
            rows, offset = [], 0
            while True:
                r = s.get(ROWS_API, params={"dataset": "ilos-vigil/steam-review-aspect-dataset", "config": "default",
                                            "split": split, "offset": offset, "length": 100}, timeout=30)
                r.raise_for_status()
                j = r.json()
                batch = [x["row"] for x in j.get("rows", [])]
                rows += batch
                offset += len(batch)
                if not batch or offset >= j.get("num_rows_total", 0):
                    break
                time.sleep(0.5)
            cache.write_text("\n".join(json.dumps(x, ensure_ascii=True) for x in rows), encoding="utf-8")
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").split("\n") if line.strip()]
        out[split] = X.bench_frame(rows, split)
    (BENCH_DIR / "SOURCE.txt").write_text(f"{X.BENCH_SOURCE}\nDownloaded via {ROWS_API}\n", encoding="utf-8")
    return out["train"], out["test"]


def save_demo_models(kept: dict, corpus_info: dict) -> list[str]:
    if DEMO_MODELS.exists():
        shutil.rmtree(DEMO_MODELS)
    DEMO_MODELS.mkdir(parents=True)
    saved = []
    for kind, k in kept.items():
        size_mb = k["metrics"]["model_size_bytes"] / 1e6
        if size_mb > MAX_DEMO_MODEL_MB:
            log(f"  {kind}: {size_mb:.0f} MB - too large for the demo bundle, not saved (metrics are still in results/)")
            continue
        model_id = f"steam8-{kind}-seed{k['seed']}"
        meta = {"model_id": model_id, "kind": kind, "name": M.MODEL_KINDS[kind], "version": model_id,
                "created_at": pd.Timestamp.now(tz="UTC").isoformat(), "classes": X.CLASSES, "params": {}, "seed": k["seed"],
                "abstain_threshold": (k["metrics"].get("abstention") or {}).get("threshold", 0.5),
                "dataset": {"kind": "real", "name": "Steam corpus (8 games, English)", "source": "steam_api",
                            "target": "voted_up recommendation flag", "split": k["split"], **corpus_info},
                "metrics": k["metrics"], "cross_validation": None, "has_neutral_class": False,
                "versions": X.environment() | {"sklearn": X.sklearn.__version__},
                "calibration_note": "ECE %.3f on the E1 random-split test set" % k["metrics"].get("ece", float("nan"))}
        M.save_model(k["pipe"], meta, DEMO_MODELS)
        saved.append(model_id)
    return saved


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="E1 with one seed instead of three")
    ap.add_argument("--only", choices=["e1", "e2", "e3"], nargs="+")
    a = ap.parse_args(argv)
    todo = set(a.only or ["e1", "e2", "e3"])
    RESULTS.mkdir(exist_ok=True)
    man_path = RESULTS / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    man.update(X.manifest())
    t_all = time.perf_counter()

    if todo & {"e1", "e3"}:
        log("Preparing Steam corpus")
        raw = load_corpus()
        prep = X.prepare_corpus(raw)
        write(prep.exclusions, "corpus_exclusions.csv")
        write(prep.stats, "corpus_stats.csv")
        cm = ROOT / "data" / "steam_corpus" / "manifest.json"
        corpus_manifest = json.loads(cm.read_text(encoding="utf-8")) if cm.exists() else {}
        man["corpus"] = {"raw_rows": len(raw), "kept_rows": len(prep.df), "games": sorted(prep.df["game"].unique()),
                         "collected_at": corpus_manifest.get("collected_at"), "endpoint": corpus_manifest.get("endpoint"),
                         "min_words": X.MIN_WORDS, "language_filter": "Steam API language=english + heuristic English check",
                         "per_game_query_summary": {g.get("game"): g.get("query_summary") for g in corpus_manifest.get("games", [])}}
        log(f"  kept {len(prep.df):,} of {len(raw):,} reviews")

    if "e1" in todo:
        t0 = time.perf_counter()
        seeds = (42,) if a.quick else (42, 43, 44)
        r = X.run_e1(prep.df, seeds=seeds, progress=log)
        write(r["random"], "e1_random_runs.csv")
        write(r["logo"], "e1_logo_runs.csv")
        write(r["summary"], "e1_summary.csv")
        write(r["per_game"], "e1_per_game.csv")
        if r["paired"] is not None:
            write(r["paired"], "e1_random_vs_logo_per_game.csv")
            P.save(P.e1_per_game(r["paired"], "logreg"), RESULTS / "e1_per_game_logreg.png")
        P.save(P.e1_model_comparison(r["summary"], "macro_f1"), RESULTS / "e1_macro_f1.png")
        P.save(P.e1_model_comparison(r["summary"], "balanced_accuracy"), RESULTS / "e1_balanced_accuracy.png")
        names = {"majority": "Majority", **{k: M.MODEL_KINDS[k].split(" (")[0] for k in M.MODEL_KINDS}}
        P.save(P.confusion_grid(r["confusion_random_seed0"], names), RESULTS / "e1_confusion_matrices.png")
        man["e1"] = {"config": r["config"], "integrity": r["integrity"], "seconds": round(time.perf_counter() - t0, 1),
                     "demo_models": save_demo_models(r["kept_models"], {"rows": len(prep.df)})}
        log(f"E1 done in {man['e1']['seconds']} s")

    if "e2" in todo:
        t0 = time.perf_counter()
        log("E2: loading aspect benchmark")
        try:
            tr, te = download_benchmark()
        except (requests.RequestException, ValueError, KeyError) as exc:
            log(f"E2 skipped: could not download the benchmark ({exc})")
            man["e2"] = {"error": str(exc)}
        else:
            r = X.run_e2(tr, te, progress=log)
            write(r["per_aspect"], "e2_per_aspect.csv")
            write(r["summary"], "e2_summary.csv")
            write(r["keywords"], "e2_keyword_errors.csv")
            write(r["examples"], "e2_error_examples.csv")
            P.save(P.e2_per_aspect(r["per_aspect"]), RESULTS / "e2_f1_per_aspect.png")
            man["e2"] = {"config": r["config"], "trained_top_features": r["trained_top_features"],
                         "n_train": len(tr), "n_test": len(te), "seconds": round(time.perf_counter() - t0, 1)}
            log(f"E2 done in {man['e2']['seconds']} s")

    if "e3" in todo:
        t0 = time.perf_counter()
        r = X.run_e3(prep.df, progress=log)
        write(r["overview"], "e3_games_overview.csv")
        write(r["aspects_long"], "e3_game_aspects.csv")
        write(r["chi2"], "e3_chi2_tests.csv")
        if len(r["monthly"]):
            write(r["monthly"], "e3_monthly.csv")
        # aspect evidence contains review text -> local data folder only (not committed / deployed)
        r["aspect_mentions"].to_csv(ROOT / "data" / "steam_corpus" / "e3_aspect_mentions.csv.gz", index=False, compression="gzip")
        long = r["aspects_long"]
        if len(long):
            neg = long.pivot(index="game", columns="aspect", values="negative_share").where(
                long.pivot(index="game", columns="aspect", values="reliable").fillna(False).astype(bool))
            cov = long.pivot(index="game", columns="aspect", values="coverage")
            P.save(P.heatmap(neg, "E3: share of reviews with a NEGATIVE verdict on the aspect\n(– = fewer than 30 mentions)", vmax=1),
                   RESULTS / "e3_heatmap_negative_share.png")
            P.save(P.heatmap(cov, "E3: aspect coverage (share of reviews mentioning the aspect)", cmap="Blues"),
                   RESULTS / "e3_heatmap_coverage.png")
        P.save(P.e3_recommend_vs_text(r["overview"]), RESULTS / "e3_recommend_vs_text.png")
        man["e3"] = {"config": r["config"], "seconds": round(time.perf_counter() - t0, 1)}
        log(f"E3 done in {man['e3']['seconds']} s")

    man["total_seconds"] = round(time.perf_counter() - t_all, 1)
    man_path.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    log(f"All done. Results in {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
