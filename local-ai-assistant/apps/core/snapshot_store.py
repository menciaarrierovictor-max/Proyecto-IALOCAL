import sqlite3
from pathlib import Path
from typing import Optional, Dict, Any, List

DB_PATH = Path("data") / "assistant.db"

def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def insert_snapshot(cpu: float, ram: float, battery: Optional[float], on_ac: Optional[bool],
                    top_exe: Optional[str], top_cpu: Optional[float], top_mem: Optional[float]) -> None:
    with _connect() as con:
        con.execute(
            """
            INSERT INTO system_snapshots(cpu, ram, battery, on_ac, top_exe, top_cpu, top_mem)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                float(cpu),
                float(ram),
                (None if battery is None else float(battery)),
                (None if on_ac is None else int(bool(on_ac))),
                top_exe,
                (None if top_cpu is None else float(top_cpu)),
                (None if top_mem is None else float(top_mem)),
            ),
        )
        con.commit()

def load_snapshots(limit: int = 5000) -> List[Dict[str, Any]]:
    with _connect() as con:
        rows = con.execute(
            """
            SELECT created_at, cpu, ram, battery, on_ac, top_exe, top_cpu, top_mem
            FROM system_snapshots
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]

def insert_anomaly(score: float, threshold: float, cpu: float, ram: float, top_exe: Optional[str], note: str = ""):
    with _connect() as con:
        con.execute(
            """
            INSERT INTO anomaly_events(score, threshold, cpu, ram, top_exe, note)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (float(score), float(threshold), float(cpu), float(ram), top_exe, note),
        )
        con.commit()

def latest_anomalies(limit: int = 20) -> List[Dict[str, Any]]:
    with _connect() as con:
        rows = con.execute(
            """
            SELECT created_at, score, threshold, cpu, ram, top_exe, note
            FROM anomaly_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]