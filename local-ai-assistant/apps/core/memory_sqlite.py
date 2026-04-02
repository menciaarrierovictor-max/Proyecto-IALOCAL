import sqlite3
import json
from pathlib import Path
from typing import Optional, Dict, Any

DB_PATH = Path("data") / "assistant.db"

def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def get_allow_always(action_type: str, exe: str) -> bool:
    scope = {"action_type": action_type, "exe": exe.lower()}
    scope_json = json.dumps(scope, ensure_ascii=False, sort_keys=True)

    with _connect() as con:
        row = con.execute(
            """
            SELECT 1 FROM consent_decisions
            WHERE action_type = ? AND scope_json = ? AND decision = 'allow_always'
            ORDER BY id DESC LIMIT 1
            """,
            (action_type, scope_json),
        ).fetchone()
        return row is not None

def save_allow_always(action_type: str, exe: str, note: Optional[str] = None) -> None:
    scope = {"action_type": action_type, "exe": exe.lower()}
    scope_json = json.dumps(scope, ensure_ascii=False, sort_keys=True)

    with _connect() as con:
        con.execute(
            """
            INSERT INTO consent_decisions(action_type, scope_json, decision, note)
            VALUES (?, ?, 'allow_always', ?)
            """,
            (action_type, scope_json, note),
        )
        con.commit()

def audit(event_type: str, payload: Dict[str, Any]) -> None:
    with _connect() as con:
        con.execute(
            """
            INSERT INTO audit_log(event_type, action_id, action_type, risk_level, targets_json, reason_json, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                payload.get("action_id"),
                payload.get("action_type"),
                payload.get("risk_level"),
                json.dumps(payload.get("targets", {}), ensure_ascii=False),
                json.dumps(payload.get("reason", []), ensure_ascii=False),
                json.dumps(payload.get("result", {}), ensure_ascii=False),
            ),
        )
        con.commit()
def list_consents():
    with _connect() as con:
        rows = con.execute(
            """
            SELECT id, created_at, action_type, scope_json, decision, note
            FROM consent_decisions
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

def revoke_consent(action_type: str, exe: str) -> int:
    import json
    scope = {"action_type": action_type, "exe": exe.lower()}
    scope_json = json.dumps(scope, ensure_ascii=False, sort_keys=True)

    with _connect() as con:
        cur = con.execute(
            """
            DELETE FROM consent_decisions
            WHERE action_type = ? AND scope_json = ?
            """,
            (action_type, scope_json),
        )
        con.commit()
        return cur.rowcount

def revoke_all_consents() -> int:
    with _connect() as con:
        cur = con.execute("DELETE FROM consent_decisions")
        con.commit()
        return cur.rowcount
def list_consents():
    with _connect() as con:
        rows = con.execute(
            """
            SELECT id, created_at, action_type, scope_json, decision, note
            FROM consent_decisions
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

def revoke_consent(action_type: str, exe: str) -> int:
    import json
    scope = {"action_type": action_type, "exe": exe.lower()}
    scope_json = json.dumps(scope, ensure_ascii=False, sort_keys=True)

    with _connect() as con:
        cur = con.execute(
            "DELETE FROM consent_decisions WHERE action_type = ? AND scope_json = ?",
            (action_type, scope_json),
        )
        con.commit()
        return cur.rowcount

def revoke_all_consents() -> int:
    with _connect() as con:
        cur = con.execute("DELETE FROM consent_decisions")
        con.commit()
        return cur.rowcount