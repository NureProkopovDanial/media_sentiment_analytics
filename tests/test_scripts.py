import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_cli_end_to_end(tmp_path, fixture_df, capsys):
    csv = tmp_path / "fx.csv"
    fixture_df.rename(columns={"text": "review"})[["review", "label"]].to_csv(csv, index=False)
    out = tmp_path / "o.json"
    assert load("train").main(["--input", str(csv), "--models", "logreg", "nb", "--cv", "0", "--out-json", str(out)]) == 0
    res = json.loads(out.read_text())
    assert len(res) == 2 and "accuracy" in res[0]["metrics"]
    assert "near-dups" in capsys.readouterr().out


def test_train_cli_is_reproducible(tmp_path, fixture_df):
    csv = tmp_path / "fx.csv"
    fixture_df.rename(columns={"text": "review"})[["review", "label"]].to_csv(csv, index=False)
    accs = []
    for i in range(2):
        out = tmp_path / f"o{i}.json"
        load("train").main(["--input", str(csv), "--models", "logreg", "--cv", "0", "--seed", "7", "--out-json", str(out)])
        accs.append(json.loads(out.read_text())[0]["metrics"]["confusion_matrix"])
    assert accs[0] == accs[1]


def test_prepare_imdb(tmp_path):
    for split in ("train", "test"):
        for n in ("pos", "neg"):
            d = tmp_path / "aclImdb" / split / n
            d.mkdir(parents=True)
            (d / "1_9.txt").write_text(f"{n} review text", encoding="utf-8")
    out = tmp_path / "i.csv"
    assert load("prepare_imdb").main(["--root", str(tmp_path / "aclImdb"), "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 5
    with pytest.raises(SystemExit):
        load("prepare_imdb").main(["--root", str(tmp_path / "missing"), "--out", str(out)])
