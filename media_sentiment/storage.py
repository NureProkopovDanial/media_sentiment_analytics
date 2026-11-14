"""SQLite persistence: datasets & reviews (source data) are kept separate from analysis runs & predictions (derived)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .config import get_logger, get_settings

log = get_logger("storage")

MIGRATIONS: list[str] = [
    # v1
    """
    CREATE TABLE datasets (
        dataset_id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL,
        product_id TEXT, product_name TEXT, media_category TEXT DEFAULT 'Video games',
        fingerprint TEXT, created_at TEXT NOT NULL, summary_json TEXT, provenance_json TEXT
    );
    CREATE TABLE reviews (
        dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
        review_id TEXT NOT NULL, text TEXT NOT NULL, label TEXT, published_at TEXT,
        playtime_hours REAL, votes_helpful REAL, language_guess TEXT, status TEXT,
        PRIMARY KEY (dataset_id, review_id)
    );
    CREATE TABLE analysis_runs (
        run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
        model_id TEXT NOT NULL, model_name TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL,
        threshold REAL, aspect_profile TEXT, scorer TEXT, n_reviews INTEGER, params_json TEXT
    );
    CREATE TABLE predictions (
        run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
        review_id TEXT NOT NULL, status TEXT, label TEXT, confidence REAL, probs_json TEXT,
        PRIMARY KEY (run_id, review_id)
    );
    CREATE TABLE aspect_predictions (
        run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
        review_id TEXT NOT NULL, aspect TEXT NOT NULL, label TEXT, compound REAL, snippet TEXT
    );
    CREATE INDEX idx_aspect_run ON aspect_predictions(run_id, aspect);
    CREATE TABLE experiments (
        experiment_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, name TEXT, config_json TEXT, results_json TEXT
    );
    """,
    # v2 (3.1): keyword evidence for aspect mentions; manual annotation (small validation sample)
    """
    ALTER TABLE aspect_predictions ADD COLUMN matched TEXT;
    CREATE TABLE annotations (
        dataset_id TEXT NOT NULL, review_id TEXT NOT NULL, annotator TEXT NOT NULL,
        overall TEXT, aspects_json TEXT, note TEXT, created_at TEXT NOT NULL,
        PRIMARY KEY (dataset_id, review_id, annotator)
    );
    """,
]


class StorageError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str | None = None):
        s = get_settings()
        s.ensure_dirs()
        self.path = Path(path) if path else s.db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        except sqlite3.Error as exc:
            c.rollback()
            log.error("database error: %s", exc)
            raise StorageError(f"Database error: {exc}") from exc
        finally:
            c.close()

    def _migrate(self) -> None:
        with self.conn() as c:
            ver = c.execute("PRAGMA user_version").fetchone()[0]
            for i, sql in enumerate(MIGRATIONS[ver:], start=ver):
                c.executescript(sql)
                c.execute(f"PRAGMA user_version = {i + 1}")
                log.info("applied schema migration v%d", i + 1)

    # ---------------------------------------------------------------- datasets
    def find_dataset_by_fingerprint(self, fp: str) -> str | None:
        with self.conn() as c:
            r = c.execute("SELECT dataset_id FROM datasets WHERE fingerprint=?", (fp,)).fetchone()
        return r["dataset_id"] if r else None

    def add_dataset(self, df: pd.DataFrame, *, name: str, source: str, summary: dict, product_id: str | None = None,
                    product_name: str | None = None, media_category: str = "Video games",
                    provenance: dict | None = None) -> tuple[str, bool]:
        """Persist a prepared dataset. Returns (dataset_id, created). Re-importing identical content returns the
        existing dataset (created=False) instead of duplicating it."""
        fp = summary.get("fingerprint")
        if fp:
            existing = self.find_dataset_by_fingerprint(fp)
            if existing:
                return existing, False
        dsid = "ds_" + uuid.uuid4().hex[:10]
        with self.conn() as c:
            c.execute("INSERT INTO datasets VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (dsid, name, source, product_id, product_name, media_category, fp, _now(),
                       json.dumps(summary, default=str), json.dumps(provenance or {}, default=str)))
            self._insert_reviews(c, dsid, df)
        return dsid, True

    @staticmethod
    def _insert_reviews(c: sqlite3.Connection, dsid: str, df: pd.DataFrame) -> int:
        rows = []
        for r in df.itertuples():
            pub = getattr(r, "published_at", None)
            rows.append((dsid, str(r.review_id), str(r.text), None if pd.isna(r.label) else r.label,
                         None if pd.isna(pub) else pd.Timestamp(pub).isoformat(),
                         None if pd.isna(r.playtime_hours) else float(r.playtime_hours),
                         None if pd.isna(r.votes_helpful) else float(r.votes_helpful),
                         getattr(r, "language_guess", None), getattr(r, "status", None)))
        cur = c.executemany("INSERT OR IGNORE INTO reviews VALUES (?,?,?,?,?,?,?,?,?)", rows)
        return cur.rowcount if cur.rowcount is not None else 0

    def append_reviews(self, dataset_id: str, df: pd.DataFrame) -> int:
        """Add reviews to an existing dataset; review_ids already present are ignored (no duplicates). Returns #new."""
        with self.conn() as c:
            before = c.execute("SELECT COUNT(*) FROM reviews WHERE dataset_id=?", (dataset_id,)).fetchone()[0]
            self._insert_reviews(c, dataset_id, df)
            after = c.execute("SELECT COUNT(*) FROM reviews WHERE dataset_id=?", (dataset_id,)).fetchone()[0]
        return after - before

    def list_datasets(self) -> pd.DataFrame:
        with self.conn() as c:
            rows = c.execute("""SELECT d.dataset_id, d.name, d.source, d.product_id, d.product_name, d.media_category,
                d.created_at, (SELECT COUNT(*) FROM reviews r WHERE r.dataset_id=d.dataset_id) AS n_reviews,
                (SELECT COUNT(*) FROM analysis_runs a WHERE a.dataset_id=d.dataset_id) AS n_runs
                FROM datasets d ORDER BY d.created_at DESC""").fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=["dataset_id", "name", "source", "product_id",
                           "product_name", "media_category", "created_at", "n_reviews", "n_runs"])

    def get_dataset(self, dataset_id: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["summary"] = json.loads(d.pop("summary_json") or "{}")
        d["provenance"] = json.loads(d.pop("provenance_json") or "{}")
        return d

    def get_reviews(self, dataset_id: str) -> pd.DataFrame:
        with self.conn() as c:
            df = pd.read_sql_query("SELECT * FROM reviews WHERE dataset_id=?", c, params=(dataset_id,))
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce", format="ISO8601")
        return df

    def delete_dataset(self, dataset_id: str) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM datasets WHERE dataset_id=?", (dataset_id,))

    # ---------------------------------------------------------------- analysis runs
    def find_run(self, dataset_id: str, model_id: str, aspect_profile: str, threshold: float) -> str | None:
        with self.conn() as c:
            r = c.execute("SELECT run_id FROM analysis_runs WHERE dataset_id=? AND model_id=? AND aspect_profile=? AND threshold=?",
                          (dataset_id, model_id, aspect_profile, threshold)).fetchone()
        return r["run_id"] if r else None

    def save_run(self, *, dataset_id: str, model_meta: dict, threshold: float, aspect_profile: str, scorer: str,
                 predictions: pd.DataFrame, aspect_rows: list[tuple], params: dict | None = None) -> str:
        """predictions: columns review_id,status,label,confidence + p_<class> columns, aligned to the dataset's reviews."""
        run_id = "run_" + uuid.uuid4().hex[:10]
        prob_cols = [c for c in predictions.columns if c.startswith("p_")]
        with self.conn() as c:
            c.execute("INSERT INTO analysis_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (run_id, dataset_id, model_meta["model_id"], model_meta["name"], model_meta["version"], _now(),
                       threshold, aspect_profile, scorer, len(predictions), json.dumps(params or {})))
            c.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?)", [
                (run_id, str(r["review_id"]), r["status"], r["label"],
                 None if pd.isna(r["confidence"]) else float(r["confidence"]),
                 json.dumps({k: (None if pd.isna(r[k]) else float(r[k])) for k in prob_cols}))
                for _, r in predictions.iterrows()])
            if aspect_rows:
                c.executemany("INSERT INTO aspect_predictions (run_id, review_id, aspect, label, compound, snippet, matched) "
                              "VALUES (?,?,?,?,?,?,?)",
                              [(run_id, *row) if len(row) == 6 else (run_id, *row, None) for row in aspect_rows])
        return run_id

    def list_runs(self, dataset_id: str | None = None) -> pd.DataFrame:
        q = "SELECT a.*, d.name AS dataset_name, d.product_name FROM analysis_runs a JOIN datasets d USING(dataset_id)"
        args: tuple = ()
        if dataset_id:
            q += " WHERE a.dataset_id=?"
            args = (dataset_id,)
        with self.conn() as c:
            return pd.read_sql_query(q + " ORDER BY a.created_at DESC", c, params=args)

    def get_run_frame(self, run_id: str) -> pd.DataFrame:
        """Reviews joined with this run's predictions (one row per review)."""
        with self.conn() as c:
            df = pd.read_sql_query("""SELECT r.dataset_id, r.review_id, r.text, r.label AS original_label, r.published_at,
                r.playtime_hours, r.votes_helpful, r.language_guess, p.status, p.label AS predicted, p.confidence, p.probs_json
                FROM predictions p JOIN analysis_runs a ON a.run_id=p.run_id
                JOIN reviews r ON r.dataset_id=a.dataset_id AND r.review_id=p.review_id
                WHERE p.run_id=?""", c, params=(run_id,))
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce", format="ISO8601")
        return df

    def get_aspects(self, run_id: str) -> pd.DataFrame:
        with self.conn() as c:
            return pd.read_sql_query("SELECT * FROM aspect_predictions WHERE run_id=?", c, params=(run_id,))

    def delete_run(self, run_id: str) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM analysis_runs WHERE run_id=?", (run_id,))

    def delete_all_runs(self) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM analysis_runs")

    def get_run(self, run_id: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM analysis_runs WHERE run_id=?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["params"] = json.loads(d.pop("params_json") or "{}")
        return d

    # ---------------------------------------------------------------- manual annotation
    def save_annotation(self, dataset_id: str, review_id: str, annotator: str, overall: str | None,
                        aspects: dict[str, str], note: str = "") -> None:
        with self.conn() as c:
            c.execute("INSERT OR REPLACE INTO annotations VALUES (?,?,?,?,?,?,?)",
                      (dataset_id, str(review_id), annotator, overall, json.dumps(aspects), note, _now()))

    def get_annotations(self, dataset_id: str | None = None) -> pd.DataFrame:
        q, args = "SELECT * FROM annotations", ()
        if dataset_id:
            q, args = q + " WHERE dataset_id=?", (dataset_id,)
        with self.conn() as c:
            df = pd.read_sql_query(q + " ORDER BY created_at", c, params=args)
        df["aspects"] = [json.loads(x or "{}") for x in df["aspects_json"]] if len(df) else []
        return df

    # ---------------------------------------------------------------- experiments, maintenance
    def save_experiment(self, name: str, config: dict, results: dict) -> str:
        eid = "exp_" + uuid.uuid4().hex[:10]
        with self.conn() as c:
            c.execute("INSERT INTO experiments VALUES (?,?,?,?,?)",
                      (eid, _now(), name, json.dumps(config, default=str), json.dumps(results, default=str)))
        return eid

    def list_experiments(self) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
        return [{**dict(r), "config": json.loads(r["config_json"]), "results": json.loads(r["results_json"])} for r in rows]

    def backup(self) -> Path:
        dest = get_settings().backups_dir
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / f"msa-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.sqlite3"
        with self.conn() as src:
            dst = sqlite3.connect(out)
            try:
                src.backup(dst)
            finally:
                dst.close()
        return out

    def purge_runs_older_than(self, days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        with self.conn() as c:
            return c.execute("DELETE FROM analysis_runs WHERE created_at < ?", (cutoff,)).rowcount
