"""
SQLite state manager — WAL mode for concurrent access.
All mutations go through this module.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from config import DB_PATH

_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    if not hasattr(_local, "conn") or _local.conn is None:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        _local.conn = conn
    return _local.conn


@contextmanager
def get_db():
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db():
    """Create all tables if they don't exist."""
    with get_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS articles (
            doi TEXT PRIMARY KEY,
            article_id TEXT,
            title TEXT,
            published_date TEXT,
            subject_areas TEXT,
            has_tpr INTEGER DEFAULT 0,
            tpr_url TEXT,
            stage0_done INTEGER DEFAULT 0,
            stage1_done INTEGER DEFAULT 0,
            stage2_done INTEGER DEFAULT 0,
            stage3_done INTEGER DEFAULT 0,
            stage4_done INTEGER DEFAULT 0,
            stage5_done INTEGER DEFAULT 0,
            stage5_passed INTEGER DEFAULT 0,
            stage6_done INTEGER DEFAULT 0,
            error_log TEXT DEFAULT '[]',
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS fulltext (
            doi TEXT PRIMARY KEY,
            xml_raw TEXT,
            markdown TEXT,
            word_count INTEGER,
            token_count_approx INTEGER,
            FOREIGN KEY (doi) REFERENCES articles(doi)
        );

        CREATE TABLE IF NOT EXISTS peer_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doi TEXT,
            round INTEGER DEFAULT 1,
            reviewer_id INTEGER,
            reviewer_text TEXT,
            editor_decision TEXT,
            author_response TEXT,
            word_count INTEGER,
            FOREIGN KEY (doi) REFERENCES articles(doi)
        );

        CREATE TABLE IF NOT EXISTS api_usage (
            date TEXT,
            api_type TEXT,
            hits_used INTEGER DEFAULT 0,
            PRIMARY KEY (date, api_type)
        );

        CREATE TABLE IF NOT EXISTS dataset_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doi TEXT,
            split TEXT,
            token_count INTEGER,
            subject_area TEXT,
            summary TEXT,
            FOREIGN KEY (doi) REFERENCES articles(doi)
        );

        CREATE INDEX IF NOT EXISTS idx_articles_has_tpr ON articles(has_tpr);
        CREATE INDEX IF NOT EXISTS idx_articles_stage ON articles(stage0_done, stage1_done, stage2_done);
        CREATE INDEX IF NOT EXISTS idx_articles_date ON articles(published_date);
        CREATE INDEX IF NOT EXISTS idx_peer_reviews_doi ON peer_reviews(doi);
        """)


# ── Article helpers ────────────────────────────────────────────────────────

def upsert_article(doi: str, **fields):
    fields["updated_at"] = "datetime('now')"
    cols = ", ".join(fields.keys())
    placeholders = ", ".join(["?" if k != "updated_at" else "datetime('now')" for k in fields])
    vals = [v for k, v in fields.items() if k != "updated_at"]

    set_clause = ", ".join(
        f"{k}=?" if k != "updated_at" else f"{k}=datetime('now')"
        for k in fields
    )
    set_vals = [v for k, v in fields.items() if k != "updated_at"]

    with get_db() as conn:
        conn.execute(
            f"""
            INSERT INTO articles (doi, {cols})
            VALUES (?, {placeholders})
            ON CONFLICT(doi) DO UPDATE SET {set_clause}
            """,
            [doi] + vals + set_vals,
        )


def get_article(doi: str) -> Optional[sqlite3.Row]:
    with get_db() as conn:
        return conn.execute("SELECT * FROM articles WHERE doi=?", (doi,)).fetchone()


def fetch_articles_for_stage(stage: int, limit: Optional[int] = None) -> list:
    """Return articles ready to process for the given stage."""
    stage_conditions = {
        1: "stage0_done=1 AND stage1_done=0",
        2: "has_tpr=1 AND stage1_done=1 AND stage2_done=0",
        3: "has_tpr=1 AND stage2_done=1 AND stage3_done=0",
        4: "stage3_done=1 AND stage4_done=0",
        5: "stage4_done=1 AND stage5_done=0",
        6: "stage5_done=1 AND stage5_passed=1 AND stage6_done=0",
    }
    condition = stage_conditions[stage]
    sql = f"SELECT * FROM articles WHERE {condition} ORDER BY published_date DESC"
    if limit:
        sql += f" LIMIT {limit}"
    with get_db() as conn:
        return conn.execute(sql).fetchall()


def append_error(doi: str, msg: str):
    with get_db() as conn:
        row = conn.execute("SELECT error_log FROM articles WHERE doi=?", (doi,)).fetchone()
        if row:
            errors = json.loads(row["error_log"] or "[]")
            errors.append(msg)
            conn.execute(
                "UPDATE articles SET error_log=?, updated_at=datetime('now') WHERE doi=?",
                (json.dumps(errors), doi),
            )


# ── Fulltext helpers ───────────────────────────────────────────────────────

def upsert_fulltext(doi: str, xml_raw: str, markdown: str, word_count: int, token_count: int):
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO fulltext (doi, xml_raw, markdown, word_count, token_count_approx)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(doi) DO UPDATE SET
                xml_raw=excluded.xml_raw,
                markdown=excluded.markdown,
                word_count=excluded.word_count,
                token_count_approx=excluded.token_count_approx
            """,
            (doi, xml_raw, markdown, word_count, token_count),
        )


def get_fulltext(doi: str) -> Optional[sqlite3.Row]:
    with get_db() as conn:
        return conn.execute("SELECT * FROM fulltext WHERE doi=?", (doi,)).fetchone()


# ── Peer review helpers ────────────────────────────────────────────────────

def insert_peer_reviews(doi: str, reviews: list[dict]):
    """Insert parsed peer review records. Clears existing records for doi first."""
    with get_db() as conn:
        conn.execute("DELETE FROM peer_reviews WHERE doi=?", (doi,))
        conn.executemany(
            """
            INSERT INTO peer_reviews
                (doi, round, reviewer_id, reviewer_text, editor_decision, author_response, word_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    doi,
                    r.get("round", 1),
                    r.get("reviewer_id"),
                    r.get("reviewer_text", ""),
                    r.get("editor_decision"),
                    r.get("author_response"),
                    len((r.get("reviewer_text") or "").split()),
                )
                for r in reviews
            ],
        )


def get_peer_reviews(doi: str, round_: int = 1) -> list:
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM peer_reviews WHERE doi=? AND round=? ORDER BY reviewer_id",
            (doi, round_),
        ).fetchall()


# ── API usage helpers ──────────────────────────────────────────────────────

def get_api_hits_today(api_type: str) -> int:
    from datetime import date
    today = date.today().isoformat()
    with get_db() as conn:
        row = conn.execute(
            "SELECT hits_used FROM api_usage WHERE date=? AND api_type=?",
            (today, api_type),
        ).fetchone()
    return row["hits_used"] if row else 0


def increment_api_hits(api_type: str, n: int = 1):
    from datetime import date
    today = date.today().isoformat()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO api_usage (date, api_type, hits_used) VALUES (?, ?, ?)
            ON CONFLICT(date, api_type) DO UPDATE SET hits_used=hits_used+?
            """,
            (today, api_type, n, n),
        )


# ── Dataset sample helpers ─────────────────────────────────────────────────

def upsert_dataset_sample(doi: str, split: str, token_count: int, subject_area: str, summary: str):
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO dataset_samples (doi, split, token_count, subject_area, summary)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            (doi, split, token_count, subject_area, summary),
        )


# ── Status report ──────────────────────────────────────────────────────────

def status_report() -> dict:
    with get_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        tpr_yes = conn.execute("SELECT COUNT(*) FROM articles WHERE has_tpr=1").fetchone()[0]
        tpr_no = conn.execute("SELECT COUNT(*) FROM articles WHERE has_tpr=2").fetchone()[0]
        s2 = conn.execute("SELECT COUNT(*) FROM articles WHERE stage2_done=1").fetchone()[0]
        s3 = conn.execute("SELECT COUNT(*) FROM articles WHERE stage3_done=1").fetchone()[0]
        s4 = conn.execute("SELECT COUNT(*) FROM articles WHERE stage4_done=1").fetchone()[0]
        s5_pass = conn.execute("SELECT COUNT(*) FROM articles WHERE stage5_passed=1").fetchone()[0]
        s6 = conn.execute("SELECT COUNT(*) FROM articles WHERE stage6_done=1").fetchone()[0]
        oa_today = get_api_hits_today("openaccess")
    return {
        "total_dois": total,
        "tpr_confirmed": tpr_yes,
        "tpr_absent": tpr_no,
        "tpr_unknown": total - tpr_yes - tpr_no,
        "fulltext_downloaded": s2,
        "pdf_downloaded": s3,
        "pdf_converted": s4,
        "passed_filter": s5_pass,
        "in_dataset": s6,
        "oa_api_hits_today": oa_today,
    }
