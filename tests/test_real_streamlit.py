"""Runs app.py in REAL Streamlit (streamlit.testing.v1.AppTest) for every page. Skipped where Streamlit is not installed
(e.g. the development sandbox); executed by `python scripts/run_all.py` on the author's computer."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["home", "import", "datasets", "results", "compare", "single", "experiments", "models", "annotation"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_in_real_streamlit(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["nav"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_single_review_in_real_streamlit(predictor):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["nav"] = "single"
    at.session_state["single_text"] = "The story is excellent, but the game crashes constantly."
    at.run()
    analyse = [b for b in at.button if b.label == "Аналізувати"]
    assert analyse, "button not found"
    analyse[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    shown = " ".join(str(x.value) for x in list(at.success) + list(at.error) + list(at.warning))
    assert any(w in shown for w in ("Позитивний", "Негативний", "Невизначено"))


def test_real_bundle_pages_if_present(monkeypatch):
    """When the repository already contains real results, the research pages must render them."""
    root = Path(APP).parent
    if not (root / "results" / "manifest.json").exists():
        pytest.skip("no bundled results yet")
    monkeypatch.setenv("MSA_RESULTS_DIR", str(root / "results"))
    monkeypatch.setenv("MSA_DEMO_MODELS_DIR", str(root / "demo_models"))
    for page in ("home", "experiments", "compare", "results"):
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["nav"] = page
        at.run()
        assert not at.exception, (page, [e.value for e in at.exception])
