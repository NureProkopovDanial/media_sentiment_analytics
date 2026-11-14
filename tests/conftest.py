import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("MSA_DEMO_MODELS_DIR", str(tmp_path / "demo_models"))
    monkeypatch.setenv("MSA_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("MSA_RAISE_ERRORS", "1")
    yield


@pytest.fixture(scope="session")
def fixture_df():
    from media_sentiment.devfixture import synthetic_reviews
    return synthetic_reviews(150)


@pytest.fixture(scope="session")
def splits(fixture_df):
    from media_sentiment.datasets import make_splits
    return make_splits(fixture_df)


@pytest.fixture(scope="session")
def trained(splits):
    from media_sentiment.models import train_and_evaluate, load_model
    import tempfile
    tr, va, te, _ = splits
    out = {}
    for kind in ("logreg", "nb", "rf", "svm_cal"):
        out[kind] = train_and_evaluate(kind, tr, va, te, dataset_info={"kind": "synthetic_fixture", "name": "fx"}, cv_folds=0, save=False)
    return out


@pytest.fixture()
def predictor(splits):
    """A saved + reloaded logreg Predictor (exercises persistence)."""
    from media_sentiment.models import Predictor, load_model, train_and_evaluate
    tr, va, te, _ = splits
    meta = train_and_evaluate("logreg", tr, va, te, dataset_info={"kind": "synthetic_fixture", "name": "fx"}, cv_folds=0, save=True)
    pipe, meta = load_model(meta["model_id"])
    return Predictor(pipe, meta)
