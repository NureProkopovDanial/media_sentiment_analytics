import pandas as pd
import pytest
from media_sentiment import datasets as D
from media_sentiment.analysis import run_analysis
from media_sentiment.storage import Store


def make_ds(n=40):
    raw = pd.DataFrame({"review": [f"The graphics are amazing number {i}" if i % 2 else f"Terrible crashes and awful servers {i}" for i in range(n)],
                        "voted_up": [i % 2 for i in range(n)],
                        "timestamp_created": [1_700_000_000 + 86_400 * i for i in range(n)]})
    return D.prepare_dataset(raw, D.suggest_mapping(raw))


def test_dataset_import_is_idempotent():
    st, p = Store(), make_ds()
    id1, c1 = st.add_dataset(p.df, name="a", source="csv", summary=p.summary)
    id2, c2 = st.add_dataset(p.df, name="a again", source="csv", summary=p.summary)
    assert c1 and not c2 and id1 == id2
    assert len(st.list_datasets()) == 1 and st.list_datasets().loc[0, "n_reviews"] == 40


def test_append_reviews_ignores_existing_ids():
    st, p = Store(), make_ds()
    dsid, _ = st.add_dataset(p.df, name="a", source="steam", summary=p.summary)
    assert st.append_reviews(dsid, p.df) == 0
    extra = p.df.head(2).assign(review_id=["new1", "new2"])
    assert st.append_reviews(dsid, extra) == 2 and len(st.get_reviews(dsid)) == 42


def test_run_is_not_duplicated_on_rerun_and_reanalysis_does_not_copy_source(predictor):
    st, p = Store(), make_ds()
    dsid, _ = st.add_dataset(p.df, name="a", source="csv", summary=p.summary)
    r1, created1 = run_analysis(st, dsid, predictor)
    r2, created2 = run_analysis(st, dsid, predictor)          # simulated Streamlit rerun
    assert created1 and not created2 and r1 == r2
    assert len(st.list_runs(dsid)) == 1
    r3, created3 = run_analysis(st, dsid, predictor, force=True)  # explicit reanalysis
    assert created3 and len(st.list_runs(dsid)) == 2
    assert len(st.get_reviews(dsid)) == 40                       # source rows untouched
    frame = st.get_run_frame(r1)
    assert len(frame) == 40 and frame["review_id"].is_unique


def test_run_outputs_and_aspects(predictor):
    st, p = Store(), make_ds()
    dsid, _ = st.add_dataset(p.df, name="a", source="csv", summary=p.summary)
    rid, _ = run_analysis(st, dsid, predictor)
    frame, asp = st.get_run_frame(rid), st.get_aspects(rid)
    assert set(frame["predicted"]) <= {"Positive", "Negative", "Uncertain", "Unsupported"}
    assert {"Graphics & Visuals", "Bugs & Stability"} <= set(asp["aspect"])
    assert frame["published_at"].notna().all()


def test_delete_dataset_cascades_and_run_delete(predictor):
    st, p = Store(), make_ds()
    dsid, _ = st.add_dataset(p.df, name="a", source="csv", summary=p.summary)
    rid, _ = run_analysis(st, dsid, predictor)
    st.delete_run(rid)
    assert st.list_runs().empty and len(st.get_reviews(dsid)) == 40
    rid, _ = run_analysis(st, dsid, predictor)
    st.delete_dataset(dsid)
    assert st.list_datasets().empty and st.list_runs().empty and st.get_aspects(rid).empty


def test_backup_and_migration_version(tmp_path):
    st = Store()
    assert st.backup().exists()
    with st.conn() as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] >= 1
    Store()  # re-init on existing db is safe


def test_experiment_persistence():
    st = Store()
    eid = st.save_experiment("t", {"seed": 1}, {"acc": 0.9})
    assert st.list_experiments()[0]["experiment_id"] == eid


def test_custom_aspect_profile_run_is_separate_and_restricted(predictor):
    from media_sentiment.aspects import GAME_ASPECTS, make_profile
    st, p = Store(), make_ds()
    dsid, _ = st.add_dataset(p.df, name="a", source="csv", summary=p.summary)
    prof = make_profile(GAME_ASPECTS, ["Bugs & Stability"])
    r_custom, c1 = run_analysis(st, dsid, predictor, profile_name="Video games (custom x)", profile=prof)
    r_full, c2 = run_analysis(st, dsid, predictor)
    assert c1 and c2 and r_custom != r_full
    assert set(st.get_aspects(r_custom)["aspect"]) == {"Bugs & Stability"}
