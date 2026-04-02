import json
from pathlib import Path

def load_policy(path: str = "config/policy.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
def get_app_path(exe: str, path: str = "config/policy.json") -> str | None:
    policy = load_policy(path)
    m = policy.get("app_paths", {}) or {}
    return m.get(exe.lower()) or m.get(exe)