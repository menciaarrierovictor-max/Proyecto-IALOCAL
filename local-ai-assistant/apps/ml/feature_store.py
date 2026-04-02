import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math

DB_PATH = Path("data") / "assistant.db"

# outcomes -> label binaria (puedes ajustar)
POS_OUTCOMES = {"executed", "accepted"}
NEG_OUTCOMES = {"rejected"}  # "snoozed" lo podemos tratar aparte luego

def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def load_feedback(limit: int = 20000):
    with _connect() as con:
        rows = con.execute(
            """
            SELECT rec_id, created_at, action_type, exe, outcome
            FROM recommendation_feedback
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]

def build_vocab(rows: List[Dict]) -> Tuple[Dict[str, int], Dict[str, int]]:
    action_set = sorted({(r.get("action_type") or "").strip() for r in rows if r.get("action_type")})
    exe_set = sorted({(r.get("exe") or "").strip().lower() for r in rows if r.get("exe")})

    action2id = {a: i for i, a in enumerate(action_set)}
    exe2id = {e: i for i, e in enumerate(exe_set)}
    return action2id, exe2id

def make_examples(rows: List[Dict], action2id: Dict[str, int], exe2id: Dict[str, int]):
    """
    Features:
      - one-hot action_type
      - one-hot exe
      - bias term (implícito en la red)
    Label:
      - 1 si outcome en POS_OUTCOMES
      - 0 si outcome en NEG_OUTCOMES
    """
    X = []
    y = []

    for r in rows:
        outcome = (r.get("outcome") or "").strip().lower()
        if outcome not in POS_OUTCOMES and outcome not in NEG_OUTCOMES:
            continue  # ignoramos por ahora snoozed y otros

        action = (r.get("action_type") or "").strip()
        exe = (r.get("exe") or "").strip().lower()

        if action not in action2id or exe not in exe2id:
            continue

        xa = [0.0] * len(action2id)
        xe = [0.0] * len(exe2id)
        xa[action2id[action]] = 1.0
        xe[exe2id[exe]] = 1.0

        X.append(xa + xe)
        y.append(1.0 if outcome in POS_OUTCOMES else 0.0)

    return X, y