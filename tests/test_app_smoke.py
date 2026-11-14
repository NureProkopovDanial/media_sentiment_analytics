"""Smoke-runs app.py page code with a fake Streamlit (see fake_streamlit.py). This checks that page code executes end-to-end
against real storage/models; it is NOT a substitute for launching the real app."""
import importlib
import io
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fake_streamlit import make  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"
PAGES = ["Start", "Overview", "Single review", "Data import", "Datasets & runs", "Aspect analytics", "Game comparison", "Experiments",
         "Benchmarking", "Annotation", "Reports & export", "Methodology"]


def run_app(monkeypatch, page, clicks=(), uploads=None, texts=None, session=None):
    fake = make(page, set(clicks), uploads, texts)
    if session:
        fake.session_state.update(session)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    runpy.run_path(str(APP), run_name="__main__")
    return fake


@pytest.fixture()
def populated(predictor):
    from media_sentiment.analysis import run_analysis
    from media_sentiment.storage import Store
    from tests.test_storage_workflow import make_ds
    st, p = Store(), make_ds(60)
    dsid, _ = st.add_dataset(p.df, name="demo", source="csv", summary=p.summary, product_name="Demo")
    run_analysis(st, dsid, predictor)
    return dsid


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_empty(monkeypatch, page):
    fake = run_app(monkeypatch, page)
    assert not any("Traceback" in t for _, t in fake.messages)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_populated(monkeypatch, populated, page):
    run_app(monkeypatch, page)


def test_single_review_analyse(monkeypatch, predictor):
    fake = run_app(monkeypatch, "Single review", clicks={"Analyse"}, session={"single_text": "The graphics are amazing but the servers are terrible."})
    assert any(k in ("success", "error", "warning") for k, _ in fake.messages)


@pytest.mark.parametrize("txt", ["", "!!!", "qwxz vbnm"])
def test_single_review_bad_inputs_do_not_crash(monkeypatch, predictor, txt):
    fake = run_app(monkeypatch, "Single review", clicks={"Analyse"}, session={"single_text": txt})
    assert fake.messages and fake.messages[-1][0] in ("warning", "error", "info", "success") or fake.messages


def test_run_analysis_button_is_idempotent(monkeypatch, populated, predictor):
    from media_sentiment.storage import Store
    run_app(monkeypatch, "Datasets & runs", clicks={"Run analysis"})
    run_app(monkeypatch, "Datasets & runs", clicks={"Run analysis"})
    assert len(Store().list_runs()) == 1


def test_csv_upload_flow_saves_once(monkeypatch):
    from media_sentiment.storage import Store
    csv = ("review,voted_up\n" + "\n".join(f"great game number {i},1" if i % 2 else f"awful broken game {i},0" for i in range(30))).encode()
    up = SimpleNamespace(name="r.csv", getvalue=lambda: csv)
    s = {}
    for clicks in (["Parse file"], ["Validate"], ["Save dataset"], ["Save dataset"]):
        fake = run_app(monkeypatch, "Data import", clicks=clicks, uploads=up, session=s)
        s = dict(fake.session_state)
    assert len(Store().list_datasets()) == 1 and Store().list_datasets().loc[0, "n_reviews"] == 30


def test_benchmark_flow_on_stored_dataset(monkeypatch, fixture_df):
    from media_sentiment import datasets as D
    from media_sentiment.models import list_models
    from media_sentiment.storage import Store
    raw = fixture_df.rename(columns={"text": "review"})[["review", "label"]]
    p = D.prepare_dataset(raw, D.suggest_mapping(raw))
    Store().add_dataset(p.df, name="bench", source="file_import", summary=p.summary)
    run_app(monkeypatch, "Benchmarking", clicks={"Run benchmark"})
    assert len(list_models()) == 4 and len(Store().list_experiments()) == 1


def test_demo_model_button(monkeypatch):
    from media_sentiment.models import list_models
    run_app(monkeypatch, "Benchmarking", clicks={"Train development demo model"})
    ms = list_models()
    assert len(ms) == 1 and ms[0]["dataset"]["kind"] == "synthetic_fixture"


def test_pdf_build_button(monkeypatch, populated):
    fake = run_app(monkeypatch, "Reports & export", clicks={"Build PDF report"})
    assert not any(k == "error" for k, _ in fake.messages)
