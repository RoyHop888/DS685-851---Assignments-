"""Local SQLite history for kDB questions and evidence-backed answers."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def history_path(config: Path) -> Path:
    """Keep history beside kdb.toml, on the project's drive."""
    return Path(config).resolve().parent / "history.sqlite3"


def initialize(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                saved_analysis_iri TEXT
            )
        """)


def record(
    path: Path,
    question: str,
    answer: dict,
    saved_analysis_iri: str | None = None,
) -> int:
    """Record one answer, including its claims and citation indexes."""
    initialize(path)

    with sqlite3.connect(path) as con:
        cursor = con.execute(
            """
            INSERT INTO questions
                (created_at, question, answer, saved_analysis_iri)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                question,
                json.dumps(answer, ensure_ascii=False),
                saved_analysis_iri,
            ),
        )
        return cursor.lastrowid


def recent(path: Path, limit: int = 50) -> list[dict]:
    """Return newest questions first."""
    if not Path(path).is_file():
        return []

    with sqlite3.connect(path) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            """
            SELECT id, created_at, question, answer, saved_analysis_iri
            FROM questions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "created_at": row["created_at"],
            "question": row["question"],
            "answer": json.loads(row["answer"]),
            "saved_analysis_iri": row["saved_analysis_iri"],
        }
        for row in rows
    ]
