from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

Decision = Literal["allow", "ask", "deny"]


@dataclass
class PolicyResult:
    decision: Decision
    reason: str


class PolicyEngine:
    def __init__(self, policy_path: str = "config/policies.json") -> None:
        self.policy_path = Path(policy_path)
        self.policy = self._load_policy()

    def _load_policy(self) -> dict:
        if not self.policy_path.exists():
            raise FileNotFoundError(f"No existe el archivo de políticas: {self.policy_path}")
        with self.policy_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def reload(self) -> None:
        self.policy = self._load_policy()

    def evaluate(self, action: str, target_path: Optional[str] = None) -> PolicyResult:
        action_result = self._check_action(action)
        if action_result.decision == "deny":
            return action_result
        if action_result.decision == "ask":
            return action_result

        if target_path:
            path_result = self._check_path(target_path)
            if path_result.decision != "allow":
                return path_result

            special_result = self._check_special_rules(target_path)
            if special_result.decision != "allow":
                return special_result

        return PolicyResult("allow", "Acción y ruta permitidas por la política")

    def _check_action(self, action: str) -> PolicyResult:
        if action in self.policy.get("always_deny_actions", []):
            return PolicyResult("deny", f"La acción '{action}' está bloqueada")
        if action in self.policy.get("ask_actions", []):
            return PolicyResult("ask", f"La acción '{action}' requiere confirmación")
        if action in self.policy.get("always_allow_actions", []):
            return PolicyResult("allow", f"La acción '{action}' está permitida")
        return PolicyResult("ask", f"La acción '{action}' no está clasificada; se pide confirmación")

    def _check_path(self, target_path: str) -> PolicyResult:
        path = Path(target_path).resolve()
        path_str = str(path)

        for blocked in self.policy.get("blocked_roots", []):
            if self._is_under(path_str, blocked):
                return PolicyResult("deny", f"La ruta '{path_str}' está bloqueada")

        for allowed in self.policy.get("allowed_roots", []):
            if self._is_under(path_str, allowed):
                return PolicyResult("allow", f"La ruta '{path_str}' está permitida")

        for ask_root in self.policy.get("ask_roots", []):
            if self._is_under(path_str, ask_root):
                return PolicyResult("ask", f"La ruta '{path_str}' requiere confirmación")

        return PolicyResult("ask", f"La ruta '{path_str}' no está clasificada; se pide confirmación")

    def _check_special_rules(self, target_path: str) -> PolicyResult:
        path = Path(target_path)

        protected_names = set(self.policy.get("protected_names", []))
        never_touch_extensions = set(self.policy.get("never_touch_extensions", []))

        for part in path.parts:
            if part in protected_names:
                return PolicyResult("ask", f"La ruta contiene '{part}', que es sensible")

        if path.suffix.lower() in never_touch_extensions:
            return PolicyResult("ask", f"La extensión '{path.suffix}' es sensible")

        return PolicyResult("allow", "No se detectaron reglas especiales")

    @staticmethod
    def _is_under(path_str: str, root_str: str) -> bool:
        try:
            path = Path(path_str).resolve()
            root = Path(root_str).resolve()
            return root == path or root in path.parents
        except Exception:
            return False