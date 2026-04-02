from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MemoryStore:
    def __init__(self, memory_path: str = "config/memory.json") -> None:
        self.memory_path = Path(memory_path)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.memory_path.exists():
            return {"preferences": {}, "learned_rules": {}}
        with self.memory_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def save(self) -> None:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        with self.memory_path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def reload(self) -> None:
        self.data = self._load()

    def get_preferences(self) -> dict[str, Any]:
        return self.data.get("preferences", {})

    def get_learned_rules(self) -> dict[str, Any]:
        return self.data.get("learned_rules", {})

    def get_scope_rules(self, scope: str) -> dict[str, Any]:
        return self.data.get("learned_rules", {}).get(scope, {})

    def update_preference(self, key: str, value: Any) -> None:
        self.data.setdefault("preferences", {})[key] = value
        self.save()

    def update_learned_rule(self, scope: str, key: str, value: Any) -> None:
        self.data.setdefault("learned_rules", {}).setdefault(scope, {})[key] = value
        self.save()

    def set_scope_rules(self, scope: str, rules: dict[str, Any]) -> None:
        self.data.setdefault("learned_rules", {})[scope] = rules
        self.save()

    def get_effective_rules(self, scope: str) -> dict[str, Any]:
        effective = dict(self.get_preferences())
        effective.update(self.get_scope_rules(scope))
        return effective