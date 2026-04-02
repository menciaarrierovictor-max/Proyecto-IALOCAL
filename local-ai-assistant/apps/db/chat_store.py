from __future__ import annotations

import json
from datetime import datetime
from uuid import uuid4

from apps.db.database import get_connection


def utc_now_iso() -> str:
    return datetime.utcnow().isoformat()


def create_session(title: str = "Nueva conversación") -> dict:
    session_id = str(uuid4())
    now = utc_now_iso()

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO chat_sessions (id, title, created_at, updated_at)
        VALUES (?, ?, ?, ?)
    """, (session_id, title, now, now))

    conn.commit()
    conn.close()

    return {
        "id": session_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
    }


def get_session(session_id: str) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT id, title, created_at, updated_at
        FROM chat_sessions
        WHERE id = ?
    """, (session_id,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return None

    return dict(row)


def list_sessions() -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT
            s.id,
            s.title,
            s.created_at,
            s.updated_at,
            (
                SELECT text
                FROM chat_messages m
                WHERE m.session_id = s.id
                ORDER BY m.created_at DESC
                LIMIT 1
            ) AS last_message
        FROM chat_sessions s
        ORDER BY s.updated_at DESC
    """)

    rows = cur.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def add_message(
    session_id: str,
    role: str,
    text: str,
    action: str | None = None,
    risk_level: str | None = None,
    requires_confirmation: bool = False,
    confirmation_token: str | None = None,
    details: dict | None = None,
) -> dict:
    message_id = str(uuid4())
    now = utc_now_iso()
    details_json = json.dumps(details or {}, ensure_ascii=False)

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO chat_messages (
            id, session_id, role, text, created_at,
            action, risk_level, requires_confirmation,
            confirmation_token, details_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        message_id,
        session_id,
        role,
        text,
        now,
        action,
        risk_level,
        1 if requires_confirmation else 0,
        confirmation_token,
        details_json,
    ))

    cur.execute("""
        UPDATE chat_sessions
        SET updated_at = ?
        WHERE id = ?
    """, (now, session_id))

    conn.commit()
    conn.close()

    return {
        "id": message_id,
        "session_id": session_id,
        "role": role,
        "text": text,
        "created_at": now,
        "action": action,
        "risk_level": risk_level,
        "requires_confirmation": requires_confirmation,
        "confirmation_token": confirmation_token,
        "details": details or {},
    }


def get_messages(session_id: str) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT
            id,
            session_id,
            role,
            text,
            created_at,
            action,
            risk_level,
            requires_confirmation,
            confirmation_token,
            details_json
        FROM chat_messages
        WHERE session_id = ?
        ORDER BY created_at ASC
    """, (session_id,))

    rows = cur.fetchall()
    conn.close()

    messages = []
    for row in rows:
        item = dict(row)
        item["requires_confirmation"] = bool(item["requires_confirmation"])
        item["details"] = json.loads(item["details_json"] or "{}")
        item.pop("details_json", None)
        messages.append(item)

    return messages


def update_session_title(session_id: str, title: str) -> None:
    now = utc_now_iso()

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        UPDATE chat_sessions
        SET title = ?, updated_at = ?
        WHERE id = ?
    """, (title, now, session_id))

    conn.commit()
    conn.close()


def delete_session(session_id: str) -> bool:
    conn = get_connection()
    cur = conn.cursor()

    try:
        cur.execute("""
            SELECT id
            FROM chat_sessions
            WHERE id = ?
        """, (session_id,))
        row = cur.fetchone()

        if not row:
            conn.close()
            return False

        cur.execute("""
            DELETE FROM chat_messages
            WHERE session_id = ?
        """, (session_id,))

        cur.execute("""
            DELETE FROM chat_sessions
            WHERE id = ?
        """, (session_id,))

        conn.commit()
        deleted = cur.rowcount > 0
        conn.close()
        return deleted

    except Exception:
        conn.rollback()
        conn.close()
        raise