"""Code-path tests for the experiment pipeline. They use the SYNTHETIC fixture only: the numbers they produce are
meaningless as research results; the tests check bookkeeping (splits, exclusions, denominators, outputs)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from media_sentiment import experiments as X
from media_sentiment.devfixture import synthetic_reviews

ROOT = Path(__file__).resolve().parents[1]


def corpus(n_per_class=120, games=3, seed=0):
    df = synthetic_reviews(n_per_class, seed).drop(columns=["status"])
    rng = np.random.default_rng(seed)
    df["game"] = [f"G{i}" for i in rng.integers(0, games, len(df))]
    df["app_id"] = df["game"].str[1:].astype(int) + 10
    df["genre"] = "g"
    df["text"] = df["text"] + " I played it for many hours this year."
    df["published_at"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(rng.integers(0, 120, len(df)), unit="D")
    df["sample_natural"] = rng.random(len(df)) < 0.7
    df["sample_balanced"] = True
    return df


def test_prepare_corpus_counts_every_exclusion_step():
    base = corpus(30)
    extra = pd.DataFrame({"game": ["G0"] * 5, "app_id": 10, "genre": "g",
                          "text": ["", "!!! ???", "too short", "Das Spiel ist wirklich sehr gut und macht viel Spass",
                                   base["text"].iloc[0]],
                          "label": ["Positive"] * 5, "review_id": [f"x{i}" for i in range(5)]})
    nolab = base.head(1).assign(text="A completely new review text that nobody wrote before here", label=None, review_id="nl")
    p = X.prepare_corpus(pd.concat([base, extra, nolab], ignore_index=True))
    tot = p.exclusions.set_index("game").loc["TOTAL"]
    assert tot["empty"] == 1 and tot["unprocessable"] == 1 and tot["too_short"] == 1
    assert tot["not_english_heuristic"] == 1 and tot["duplicate_text"] == 1 and tot["missing_label"] == 1
    assert tot["kept"] == len(p.df) == tot["raw"] - 6
    assert set(p.stats["game"]) == {"G0", "G1", "G2", "TOTAL"}


def test_duplicates_removed_across_games():
    df = corpus(30)
    dup = df.head(1).assign(game="G2", review_id="dup")
    p = X.prepare_corpus(pd.concat([df, dup], ignore_index=True))
    assert p.df["text"].duplicated().sum() == 0


@pytest.fixture(scope="module")
def e1():
    p = X.prepare_corpus(corpus())
    return X.run_e1(p.df, seeds=(42, 43), kinds=["logreg", "nb"])


def test_e1_logo_never_shares_games_and_random_has_no_leakage(e1):
    for k, v in e1["integrity"].items():
        assert v["exact_duplicate_test_in_train"] == 0 and v["id_overlap"] == 0
        if k.startswith("logo_"):
            assert v["groups_in_both"] == []


def test_e1_tables_have_baseline_and_both_schemes(e1):
    s = e1["summary"]
    assert set(s["split"]) == {"random", "logo"} and "Majority baseline" in set(s["model"])
    assert (e1["random"].groupby("model").size() == 2).all()                # 2 seeds
    assert e1["logo"]["held_out_game"].nunique() == 3
    assert {"random", "logo", "drop_random_minus_logo"} <= set(e1["paired"].columns)
    base = s[(s["model"] == "Majority baseline") & (s["split"] == "random")]["balanced_accuracy_mean"].iloc[0]
    assert abs(base - 0.5) < 1e-9
    assert set(e1["kept_models"]) == {"logreg", "nb"}


def test_e1_is_reproducible():
    p = X.prepare_corpus(corpus(60))
    a = X.run_e1(p.df, seeds=(7,), kinds=["logreg"])["random"]["macro_f1"].tolist()
    b = X.run_e1(p.df, seeds=(7,), kinds=["logreg"])["random"]["macro_f1"].tolist()
    assert a == b


def bench_rows(n):
    texts = ["The story and plot are great", "Combat gameplay is fun", "Graphics look gorgeous", "The soundtrack slaps",
             "It crashes and the fps is bad", "Not worth the full price", "Looking forward to a modern model"]
    labs = [[1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 0, 1]]
    return [{"appid": 1, "review": texts[i % 7] + f" #{i}", "labels": [float(x) for x in labs[i % 7]]} for i in range(n)]


def test_bench_frame_validates_label_vector():
    with pytest.raises(ValueError):
        X.bench_frame([{"review": "x", "labels": [1, 0]}], "test")


def test_e2_dictionary_scores_and_v1_false_positive_visible():
    tr, te = X.bench_frame(bench_rows(70), "train"), X.bench_frame(bench_rows(35), "test")
    r = X.run_e2(tr, te)
    s = r["summary"].set_index(["method", "evaluated_on"])
    v2 = s.loc[("Dictionary v2 (v3.1)", "test (35)")]
    assert v2["macro_f1"] == 1.0
    kw = r["keywords"]
    v1fp = kw[(kw["method"] == "Dictionary v1 (v3.0)") & (kw["fp_reviews"] > 0)]
    assert {"looking", "model"} & set(v1fp["keyword"])           # v1 'look*' / 'mod*' errors are attributed
    assert set(r["per_aspect"]["aspect"]) == set(X.BENCH_ASPECTS)
    assert r["config"]["source"]["license"] == "CC BY 4.0"


def test_chi2_holm_adjustment_is_monotone_and_bounded():
    long = pd.DataFrame({"game": ["A", "B", "A", "B", "A", "B"], "aspect": ["x", "x", "y", "y", "z", "z"],
                         "mentions": [100, 100, 100, 100, 100, 100], "negative_share": [0.1, 0.6, 0.3, 0.35, 0.2, 0.2]})
    t = X.chi2_between_games(long).set_index("aspect")
    assert t.loc["x", "significant_0.05"] and not t.loc["y", "significant_0.05"]
    assert (t["p_holm"] >= t["p_value"]).all() and (t["p_holm"] <= 1).all()


def test_e3_uses_natural_sample_and_reports_ci():
    p = X.prepare_corpus(corpus())
    r = X.run_e3(p.df, min_mentions=5)
    o = r["overview"]
    nat = p.df[p.df["sample_natural"]].groupby("game").size()
    assert (o.set_index("game")["reviews"] == nat).all()
    assert (o["recommended_ci_low"] <= o["recommended_share"]).all() and (o["recommended_share"] <= o["recommended_ci_high"]).all()
    assert r["config"]["classifier"].startswith("logistic regression trained leave-one-game-out")


def test_collect_script_merges_samples_and_pseudonymises(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import collect_steam_corpus as C
    from media_sentiment import steam as S

    def fake_fetch(app_id, *, max_reviews, review_type, **kw):
        ids = {"all": ["1", "2", "3"], "positive": ["1", "4"], "negative": ["5"]}[review_type]
        df = pd.DataFrame({"review_id": ids, "text": [f"text {i}" for i in ids],
                           "label": ["Negative" if i == "5" else "Positive" for i in ids]})
        return S.FetchResult(df, 1, "end", 3, {"total_reviews": 10}, {"appid": app_id})
    monkeypatch.setattr(C.S, "fetch_reviews", fake_fetch)
    monkeypatch.setattr(C, "OUT", tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"games": [{"app_id": 730, "game": "CS2", "genre": "shooter"}]}))
    assert C.main(["--config", str(cfg), "--pause", "0"]) == 0
    df = pd.read_csv(tmp_path / "corpus.csv.gz")
    assert len(df) == 5 and df["sample_natural"].sum() == 3 and df["sample_balanced"].sum() == 3
    assert not set(df["review_id"].astype(str)) & {"1", "2", "3", "4", "5"}
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["games"][0]["query_summary"]["total_reviews"] == 10


def test_benchmark_downloader_paginates(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_experiments as R
    monkeypatch.setattr(R, "BENCH_DIR", tmp_path)
    rows = bench_rows(150)

    class Sess:
        def get(self, url, params=None, timeout=None):
            off, ln = params["offset"], params["length"]

            class Resp:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"rows": [{"row": r} for r in rows[off:off + ln]], "num_rows_total": len(rows)}
            return Resp()
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    tr, te = R.download_benchmark(Sess())
    assert len(tr) == 150 and len(te) == 150 and (tmp_path / "train.v2.jsonl").exists()


def test_benchmark_cache_survives_unicode_line_separators(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_experiments as R
    monkeypatch.setattr(R, "BENCH_DIR", tmp_path)
    rows = bench_rows(5)
    rows[0]["review"] = "Great story but awful\u0085servers\x1c and   more"

    class Sess:
        def get(self, url, params=None, timeout=None):
            class Resp:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"rows": [{"row": r} for r in rows[params["offset"]:params["offset"] + params["length"]]], "num_rows_total": 5}
            return Resp()
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    tr, _ = R.download_benchmark(Sess())
    tr2, _ = R.download_benchmark(Sess())          # second call reads the cache
    assert len(tr) == len(tr2) == 5 and " " in tr2["text"].iloc[0]


def test_long_texts_equal_after_truncation_are_duplicates():
    df = corpus(30)
    long_a = "the game is good and I play it " * 200 + "ending A"
    long_b = "the game is good and I play it " * 200 + "ending B"
    extra = pd.DataFrame({"game": ["G0", "G1"], "app_id": 10, "genre": "g", "text": [long_a, long_b],
                          "label": ["Positive", "Positive"], "review_id": ["la", "lb"]})
    p = X.prepare_corpus(pd.concat([df, extra], ignore_index=True))
    assert p.exclusions.set_index("game").loc["TOTAL", "duplicate_text"] == 1
    assert p.df["text"].str.len().max() <= X.MAX_CHARS
