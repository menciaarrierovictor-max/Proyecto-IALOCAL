import sqlite3
from pathlib import Path
from typing import Optional, Dict, Any, List
import json
from datetime import datetime

DB_PATH = Path("data") / "assistant.db"

def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def add_feedback(rec_id: str, action_type: str, exe: Optional[str], outcome: str, note: Optional[str] = None):
    with _connect() as con:
        con.execute(
            """
            INSERT INTO recommendation_feedback(rec_id, action_type, exe, outcome, note)
            VALUES (?, ?, ?, ?, ?)
            """,
            (rec_id, action_type, (exe.lower() if exe else None), outcome, note),
        )
        con.commit()

def snooze(key: str, until_ts_iso: str):
    with _connect() as con:
        con.execute(
            """
            INSERT INTO recommendation_snooze(snooze_key, until_ts)
            VALUES (?, ?)
            """,
            (key, until_ts_iso),
        )
        con.commit()

def is_snoozed(key: str, now_iso: Optional[str] = None) -> bool:
    now_iso = now_iso or datetime.utcnow().isoformat(timespec="seconds")
    with _connect() as con:
        row = con.execute(
            """
            SELECT 1 FROM recommendation_snooze
            WHERE snooze_key = ? AND until_ts > ?
            ORDER BY id DESC LIMIT 1
            """,
            (key, now_iso),
        ).fetchone()
        return row is not None

def list_feedback(limit: int = 50) -> List[Dict[str, Any]]:
    with _connect() as con:
        rows = con.execute(
            """
            SELECT id, created_at, rec_id, action_type, exe, outcome, note
            FROM recommendation_feedback
            ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]