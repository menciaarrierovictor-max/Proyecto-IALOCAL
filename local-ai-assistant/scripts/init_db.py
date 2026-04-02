import sqlite3
from pathlib import Path

DB_PATH = Path("data") / "assistant.db"

DDL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS consent_decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  action_type TEXT NOT NULL,
  scope_json TEXT NOT NULL,
  decision TEXT NOT NULL,          -- allow_always / deny
  note TEXT
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  event_type TEXT NOT NULL,        -- propose / execute / blocked / error
  action_id TEXT,
  action_type TEXT,
  risk_level TEXT,
  targets_json TEXT,
  reason_json TEXT,
  result_json TEXT
);

CREATE TABLE IF NOT EXISTS recommendation_feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  rec_id TEXT NOT NULL,
  action_type TEXT NOT NULL,
  exe TEXT,
  outcome TEXT NOT NULL,          -- accepted / rejected / snoozed / executed
  note TEXT
);

CREATE TABLE IF NOT EXISTS recommendation_snooze (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  snooze_key TEXT NOT NULL,       -- p.ej. "close_app:steam.exe"
  until_ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS system_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  cpu REAL NOT NULL,
  ram REAL NOT NULL,
  battery REAL,
  on_ac INTEGER,
  top_exe TEXT,
  top_cpu REAL,
  top_mem REAL
);

CREATE TABLE IF NOT EXISTS anomaly_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  score REAL NOT NULL,
  threshold REAL NOT NULL,
  cpu REAL,
  ram REAL,
  top_exe TEXT,
  note TEXT
);
"""

def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.executescript(DDL)
    print(f"✅ DB inicializada en: {DB_PATH}")

if __name__ == "__main__":
    main()
    