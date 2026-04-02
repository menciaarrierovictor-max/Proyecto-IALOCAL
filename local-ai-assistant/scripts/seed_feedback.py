import random
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import uuid
import argparse

DB_PATH = Path("data") / "assistant.db"

APPS = ["chrome.exe", "Code.exe", "Discord.exe", "Spotify.exe", "steam.exe"]
ACTIONS = ["open_app", "close_app"]

# Preferencias sintéticas (ajusta a tu gusto)
# Probabilidad base de outcome positivo (executed) por (action, exe)
P_EXEC = {
    ("open_app", "chrome.exe"): 0.85,
    ("open_app", "Code.exe"): 0.80,
    ("open_app", "Discord.exe"): 0.70,
    ("open_app", "Spotify.exe"): 0.60,
    ("open_app", "steam.exe"): 0.55,

    ("close_app", "chrome.exe"): 0.35,
    ("close_app", "Code.exe"): 0.15,
    ("close_app", "Discord.exe"): 0.25,
    ("close_app", "Spotify.exe"): 0.40,
    ("close_app", "steam.exe"): 0.30,
}

OUTCOMES = ["executed", "rejected", "snoozed"]

def ensure_tables(con: sqlite3.Connection):
    con.execute("""
    CREATE TABLE IF NOT EXISTS recommendation_feedback (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      rec_id TEXT NOT NULL,
      action_type TEXT NOT NULL,
      exe TEXT,
      outcome TEXT NOT NULL,
      note TEXT
    );
    """)
    con.commit()

def sample_outcome(p_executed: float) -> str:
    # Un poco de snooze para realismo
    # Ejecuted con p_executed; si no, parte es snoozed y parte rejected
    r = random.random()
    if r < p_executed:
        return "executed"
    # de lo que no se ejecuta, 30% snooze, 70% rejected
    return "snoozed" if random.random() < 0.30 else "rejected"

def random_timestamp(days_back: int) -> str:
    now = datetime.utcnow()
    delta = timedelta(
        days=random.randint(0, days_back),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59),
    )
    ts = now - delta
    return ts.isoformat(timespec="seconds")

def main(n: int, days_back: int, seed: int):
    random.seed(seed)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as con:
        ensure_tables(con)

        rows = []
        for _ in range(n):
            action = random.choice(ACTIONS)

            # sesgo: open_app más frecuente que close_app (simula uso real)
            if random.random() < 0.70:
                action = "open_app"
            else:
                action = "close_app"

            exe = random.choice(APPS)

            # p base + ruido pequeño para que no sea determinista
            p = P_EXEC.get((action, exe), 0.5)
            p = max(0.05, min(0.95, p + random.uniform(-0.08, 0.08)))

            outcome = sample_outcome(p)
            rec_id = str(uuid.uuid4())
            created_at = random_timestamp(days_back)

            note = "seed_data"
            rows.append((created_at, rec_id, action, exe, outcome, note))

        con.executemany(
            """
            INSERT INTO recommendation_feedback(created_at, rec_id, action_type, exe, outcome, note)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows
        )
        con.commit()

    print(f"✅ Insertadas {n} filas sintéticas en recommendation_feedback")
    print(f"📍 DB: {DB_PATH}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="número de filas a insertar")
    ap.add_argument("--days-back", type=int, default=14, help="distribución temporal hacia atrás")
    ap.add_argument("--seed", type=int, default=42, help="semilla aleatoria")
    args = ap.parse_args()
    main(args.n, args.days_back, args.seed)