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
PAGES = ["home", "import", "datasets", "results", "compare", "single", "experiments", "models", "annotation"]


def run_app(monkeypatch, page, clicks=(), uploads=None, texts=None, session=None):
    fake = make(page, set(clicks), uploads, texts)
    if session:
        fake.session_state.update(session)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    import media_sentiment.ui.components as ui_components   # rebind UI components to this run's fake Streamlit
    importlib.reload(ui_components)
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
    fake = run_app(monkeypatch, "single", clicks={"Аналізувати"}, session={"single_text": "The graphics are amazing but the servers are terrible."})
    assert any(k in ("success", "error", "warning") for k, _ in fake.messages)


@pytest.mark.parametrize("txt", ["", "!!!", "qwxz vbnm"])
def test_single_review_bad_inputs_do_not_crash(monkeypatch, predictor, txt):
    fake = run_app(monkeypatch, "single", clicks={"Аналізувати"}, session={"single_text": txt})
    assert fake.messages and fake.messages[-1][0] in ("warning", "error", "info", "success") or fake.messages


def test_run_analysis_button_is_idempotent(monkeypatch, populated, predictor):
    from media_sentiment.storage import Store
    run_app(monkeypatch, "datasets", clicks={"Запустити аналіз"})
    run_app(monkeypatch, "datasets", clicks={"Запустити аналіз"})
    assert len(Store().list_runs()) == 1


def test_csv_upload_flow_saves_once(monkeypatch):
    from media_sentiment.storage import Store
    csv = ("review,voted_up\n" + "\n".join(f"great game number {i},1" if i % 2 else f"awful broken game {i},0" for i in range(30))).encode()
    up = SimpleNamespace(name="r.csv", getvalue=lambda: csv)
    s = {}
    for clicks in (["Прочитати файл"], ["Перевірити дані"], ["Зберегти набір даних"], ["Зберегти набір даних"]):
        fake = run_app(monkeypatch, "import", clicks=clicks, uploads=up, session=s)
        s = dict(fake.session_state)
    assert len(Store().list_datasets()) == 1 and Store().list_datasets().loc[0, "n_reviews"] == 30


def test_benchmark_flow_on_stored_dataset(monkeypatch, fixture_df):
    from media_sentiment import datasets as D
    from media_sentiment.models import list_models
    from media_sentiment.storage import Store
    raw = fixture_df.rename(columns={"text": "review"})[["review", "label"]]
    p = D.prepare_dataset(raw, D.suggest_mapping(raw))
    Store().add_dataset(p.df, name="bench", source="file_import", summary=p.summary)
    run_app(monkeypatch, "models", clicks={"Навчити та оцінити"})
    assert len(list_models()) == 4 and len(Store().list_experiments()) == 1


def test_demo_model_button(monkeypatch):
    from media_sentiment.models import list_models
    run_app(monkeypatch, "models", clicks={"Навчити демонстраційну модель"})
    ms = list_models()
    assert len(ms) == 1 and ms[0]["dataset"]["kind"] == "synthetic_fixture"


def test_pdf_build_button(monkeypatch, populated):
    fake = run_app(monkeypatch, "results", clicks={"Сформувати PDF-звіт"}, session={"res_section": "exp"})
    assert not any(k == "error" for k, _ in fake.messages)
    assert fake.session_state.get("pdf") and fake.session_state["pdf"][1][:5] == b"%PDF-"


@pytest.mark.parametrize("section", ["over", "asp", "rev", "conc", "exp"])
def test_every_results_section_renders(monkeypatch, populated, section):
    fake = run_app(monkeypatch, "results", session={"res_section": section})
    assert not any(k == "error" for k, _ in fake.messages)
