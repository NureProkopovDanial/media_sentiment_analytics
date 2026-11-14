"""Smoke tests for the research pages (Start, Experiments, Game comparison, Annotation) with real page data.
The experiment bundle is produced from the SYNTHETIC fixture by the real scripts/run_experiments.py; numbers are meaningless."""
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_app_smoke import run_app  # noqa: E402
from test_experiments import bench_rows, corpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_experiments as R
    base = tmp_path_factory.mktemp("bundle")
    (base / "corpus").mkdir()
    corpus(80).to_csv(base / "corpus" / "corpus.csv.gz", index=False, compression="gzip")
    (base / "bench").mkdir()
    for split, n in (("train", 70), ("test", 35)):
        (base / "bench" / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in bench_rows(n)))
    mp = pytest.MonkeyPatch()
    mp.setattr(R, "RESULTS", base / "results")
    mp.setattr(R, "DEMO_MODELS", base / "demo_models")
    mp.setattr(R, "CORPUS", base / "corpus" / "corpus.csv.gz")
    mp.setattr(R, "BENCH_DIR", base / "bench")
    mp.setattr(R, "ROOT", base)
    (base / "data" / "steam_corpus").mkdir(parents=True)
    assert R.main(["--quick"]) == 0
    mp.undo()
    return base


@pytest.fixture()
def with_bundle(bundle, monkeypatch, tmp_path):
    monkeypatch.setenv("MSA_RESULTS_DIR", str(bundle / "results"))
    shutil.copytree(bundle / "demo_models", tmp_path / "demo_models_copy")
    monkeypatch.setenv("MSA_DEMO_MODELS_DIR", str(tmp_path / "demo_models_copy"))
    return bundle


@pytest.mark.parametrize("page,session", [("home", {}), ("compare", {}), ("compare", {"cmp_heat": "cov"}), ("results", {"res_src": "demo"})]
                         + [("experiments", {"exp_section": s}) for s in ("data", "e1", "e2", "e3", "method", "rerun")])
def test_research_pages_with_bundle(monkeypatch, with_bundle, page, session):
    fake = run_app(monkeypatch, page, session=session)
    assert not any(k == "error" for k, _ in fake.messages)


def test_demo_models_are_listed_and_usable(monkeypatch, with_bundle):
    from media_sentiment import models as M
    ms = M.list_models()
    assert ms and all(m["_origin"] == "demo" for m in ms) and ms[0]["dataset"]["kind"] == "real"
    fake = run_app(monkeypatch, "single", clicks={"Аналізувати"}, session={"single_text": "The story is excellent, but the game crashes constantly."})
    assert any(k in ("success", "error", "warning") for k, _ in fake.messages)


def test_start_tour_button_navigates(monkeypatch, with_bundle):
    fake = run_app(monkeypatch, "home", clicks={"Відкрити"})
    assert fake.session_state.get("_goto") in {"results", "compare", "single", "experiments"}


@pytest.fixture()
def two_games(predictor):
    from media_sentiment import datasets as D
    from media_sentiment.analysis import run_analysis
    from media_sentiment.storage import Store
    st = Store()
    ids = []
    for g in ("Alpha", "Beta"):
        df = corpus(60, games=1, seed=hash(g) % 100).assign(label=lambda d: d["label"])
        p = D.prepare_dataset(df, {"text": "text", "label": "label", "review_id": "review_id", "published_at": "published_at"})
        dsid, _ = st.add_dataset(p.df, name=g, source="steam_api", summary=p.summary, product_name=g, product_id=g)
        rid, _ = run_analysis(st, dsid, predictor)
        ids.append((dsid, rid))
    return ids


def test_game_comparison_from_runs(monkeypatch, two_games):
    fake = run_app(monkeypatch, "compare", session={"cmp_src": "mine", "cmp_runs": [r for _, r in two_games]})
    assert not any(k == "error" for k, _ in fake.messages)


def test_experiment_rerun_in_app(monkeypatch, two_games):
    from media_sentiment.storage import Store
    fake = run_app(monkeypatch, "experiments", clicks={"Запустити E1"}, session={"exp_section": "rerun"})
    assert fake.session_state.get("e1_inapp") is not None and len(Store().list_experiments()) == 1
    s = fake.session_state["e1_inapp"]["summary"]
    assert set(s["split"]) == {"random", "logo"}


def test_annotation_save_and_evaluate(monkeypatch, two_games):
    from media_sentiment.storage import Store
    dsid = two_games[0][0]
    s = {"ann_ds": dsid}
    for _ in range(3):
        fake = run_app(monkeypatch, "annotation", clicks={"Зберегти й далі"}, session=s)
        s = {k: v for k, v in fake.session_state.items() if k == "ann_ds"}
    ann = Store().get_annotations(dsid)
    assert len(ann) == 3 and ann["review_id"].nunique() == 3 and set(ann["overall"]) == {"Positive"}
    fake = run_app(monkeypatch, "annotation", session=s)
    assert not any(k == "error" for k, _ in fake.messages)


def test_annotation_metrics():
    from media_sentiment import annotation as N
    reviews = pd.DataFrame({"review_id": ["1", "2", "3", "4"], "label": ["Positive", "Positive", "Negative", "Negative"], "status": "ok"})
    ann = pd.DataFrame({"review_id": ["1", "2", "3", "4"], "overall": ["Positive", "Negative", "Negative", "Mixed"],
                        "aspects": [{"Story & Narrative": "Positive"}, {}, {"Bugs & Stability": "Negative"}, {}]})
    frame = pd.DataFrame({"review_id": ["1", "2", "3", "4"], "predicted": ["Positive", "Positive", "Negative", "Uncertain"]})
    asp = pd.DataFrame({"review_id": ["1", "3", "4"], "aspect": ["Story & Narrative", "Bugs & Stability", "Story & Narrative"],
                        "label": ["Positive", "Positive", "Negative"], "compound": [0.5, 0.2, -0.4], "snippet": "s"})
    ev = N.evaluate(ann, reviews, frame, asp, ["Story & Narrative", "Bugs & Stability"])
    assert ev["supplied_vs_manual"]["n"] == 3 and abs(ev["supplied_vs_manual"]["agreement"] - 2 / 3) < 1e-9
    a = ev["aspects"].set_index("aspect")
    assert a.loc["Story & Narrative", "precision"] == 0.5 and a.loc["Story & Narrative", "recall"] == 1.0
    assert a.loc["Bugs & Stability", "sentiment_accuracy"] == 0.0


def test_sample_is_reproducible_and_balanced():
    from media_sentiment import annotation as N
    rv = pd.DataFrame({"review_id": [str(i) for i in range(200)], "label": ["Positive"] * 180 + ["Negative"] * 20, "status": "ok"})
    a, b = N.draw_sample(rv, 40, 1), N.draw_sample(rv, 40, 1)
    assert a == b and len(a) == 40
    assert sum(int(i) >= 180 for i in a) == 20
