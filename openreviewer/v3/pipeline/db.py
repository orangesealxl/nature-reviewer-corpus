"""
V3 database manager.
- V2_DB: read-only (fulltext, peer_reviews, articles)
- V3_DB: read-write (CoT progress tracking)

Shard-aware: when SHARD_ID env var is set, each shard writes to its own
pipeline_v3_shard{N}.db file to avoid cross-node SQLite lock contention on
Lustre/NFS shared filesystems. Stage 8 reads from all shard files and
deduplicates by DOI.
"""

import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Optional

from config import V2_DB_PATH, V3_DB_PATH

_local = threading.local()


def _v3_db_path() -> "Path":
    """Return V3 DB path for this process.

    In shard mode (SHARD_ID env var set), each shard uses its own file
    (pipeline_v3_shard{N}.db) so parallel nodes never contend on the same
    SQLite file. Non-sharded runs (e.g. Stage 8) use the main V3_DB_PATH.
    """
    shard_id = os.getenv("SHARD_ID", "")
    if shard_id != "":
        return V3_DB_PATH.parent / f"pipeline_v3_shard{shard_id}.db"
    return V3_DB_PATH


def _get_conn(path, readonly=False) -> sqlite3.Connection:
    uri = f"file:{path}{'?mode=ro' if readonly else ''}{"&" if "?" in f"file:{path}" else "?"}cache=shared"
    conn = sqlite3.connect(f"file:{path}", uri=True, check_same_thread=False)
    if not readonly:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.row_factory = sqlite3.Row
    return conn


def _get_v2() -> sqlite3.Connection:
    if not hasattr(_local, "v2") or _local.v2 is None:
        _local.v2 = sqlite3.connect(str(V2_DB_PATH), check_same_thread=False)
        _local.v2.row_factory = sqlite3.Row
    return _local.v2


def _get_v3() -> sqlite3.Connection:
    if not hasattr(_local, "v3") or _local.v3 is None:
        conn = sqlite3.connect(str(_v3_db_path()), check_same_thread=False, timeout=60)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=60000")
        conn.row_factory = sqlite3.Row
        _local.v3 = conn
    return _local.v3


@contextmanager
def get_v3():
    conn = _get_v3()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db():
    """Create V3 tables."""
    with get_v3() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS cot_articles (
            doi          TEXT PRIMARY KEY,
            stage7_done  INTEGER DEFAULT 0,
            stage7_cot   TEXT    DEFAULT '',
            stage8_done  INTEGER DEFAULT 0,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)


# ── V2 read helpers ────────────────────────────────────────────────────────

def fetch_v2_articles_for_cot(
    limit: Optional[int] = None,
    shard_id: Optional[int] = None,
    num_shards: Optional[int] = None,
) -> list:
    """
    Fetch stage5_passed articles from V2 that haven't been processed in V3 yet.
    Uses LEFT JOIN so new articles are picked up automatically.
    shard_id / num_shards: partition by rowid % num_shards for parallel jobs.

    In shard mode, attaches both the shard-specific DB (primary write target)
    and the legacy main DB (pipeline_v3.db) so articles already completed in a
    previous non-sharded run are also skipped.
    """
    v2 = _get_v2()
    _get_v3()  # ensure shard DB is initialised (tables created)

    shard_db = _v3_db_path()
    in_shard_mode = shard_db != V3_DB_PATH
    # Legacy main DB contains records from previous non-sharded runs
    has_legacy = in_shard_mode and V3_DB_PATH.exists()

    v2.execute(f"ATTACH DATABASE '{shard_db}' AS v3db")
    if has_legacy:
        v2.execute(f"ATTACH DATABASE '{V3_DB_PATH}' AS v3legacy")
    try:
        shard_clause = ""
        if shard_id is not None and num_shards is not None:
            shard_clause = f"AND (a.rowid % {num_shards}) = {shard_id}"

        legacy_join = (
            "LEFT JOIN v3legacy.cot_articles lc ON a.doi = lc.doi"
            if has_legacy else ""
        )
        legacy_clause = (
            "AND (lc.doi IS NULL OR lc.stage7_done = 0)"
            if has_legacy else ""
        )

        sql = f"""
            SELECT a.doi, a.article_id, a.published_date, a.subject_areas
            FROM articles a
            LEFT JOIN v3db.cot_articles c ON a.doi = c.doi
            {legacy_join}
            WHERE a.stage5_passed = 1
              AND (c.doi IS NULL OR c.stage7_done = 0)
              {legacy_clause}
              {shard_clause}
            ORDER BY a.published_date DESC
        """
        if limit:
            sql += f" LIMIT {limit}"
        rows = v2.execute(sql).fetchall()
    finally:
        try:
            v2.execute("DETACH DATABASE v3db")
        except Exception:
            pass
        if has_legacy:
            try:
                v2.execute("DETACH DATABASE v3legacy")
            except Exception:
                pass
    return rows


def get_v2_fulltext(doi: str):
    v2 = _get_v2()
    return v2.execute("SELECT * FROM fulltext WHERE doi=?", (doi,)).fetchone()


def get_v2_peer_reviews(doi: str, round_: int = 1) -> list:
    v2 = _get_v2()
    return v2.execute(
        "SELECT * FROM peer_reviews WHERE doi=? AND round=? ORDER BY reviewer_id",
        (doi, round_),
    ).fetchall()


def get_v2_dataset_sample(doi: str):
    """Get V2 summary (for extracting clean summary sentences)."""
    v2 = _get_v2()
    return v2.execute("SELECT * FROM dataset_samples WHERE doi=?", (doi,)).fetchone()


def count_v2_stage5_passed() -> int:
    v2 = _get_v2()
    return v2.execute("SELECT COUNT(*) FROM articles WHERE stage5_passed=1").fetchone()[0]


# ── V3 write helpers ───────────────────────────────────────────────────────

def upsert_cot_article(doi: str, **kwargs):
    fields = ", ".join(f"{k}=excluded.{k}" for k in kwargs)
    cols = ", ".join(kwargs.keys())
    placeholders = ", ".join("?" * len(kwargs))
    with get_v3() as conn:
        conn.execute(
            f"""INSERT INTO cot_articles (doi, {cols})
                VALUES (?, {placeholders})
                ON CONFLICT(doi) DO UPDATE SET {fields}""",
            [doi] + list(kwargs.values()),
        )


def fetch_all_cot_articles() -> list:
    """
    Fetch all Stage-7-done CoT articles across all DB sources.

    Reads from the main pipeline_v3.db (legacy) plus any pipeline_v3_shard*.db
    files created by sharded Stage 7 runs. Deduplicates by DOI (first seen wins).
    Used by Stage 8 to assemble the full dataset regardless of how Stage 7 ran.
    """
    seen: set = set()
    rows: list = []

    db_paths = [V3_DB_PATH] + sorted(V3_DB_PATH.parent.glob("pipeline_v3_shard*.db"))
    for path in db_paths:
        if not path.exists():
            continue
        conn = sqlite3.connect(str(path), timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            for row in conn.execute(
                "SELECT doi, stage7_cot FROM cot_articles WHERE stage7_done=1"
            ):
                doi = row["doi"]
                if doi not in seen:
                    seen.add(doi)
                    rows.append(row)
        except sqlite3.OperationalError:
            pass  # table may not exist in an empty shard file
        finally:
            conn.close()
    return rows


def count_cot_done() -> dict:
    with get_v3() as conn:
        s7 = conn.execute("SELECT COUNT(*) FROM cot_articles WHERE stage7_done=1").fetchone()[0]
        s8 = conn.execute("SELECT COUNT(*) FROM cot_articles WHERE stage8_done=1").fetchone()[0]
    return {"stage7_done": s7, "stage8_done": s8}
