from apps.core.policy import load_policy

class Gatekeeper:
    def __init__(self, policy: dict | None = None):
        self.policy = policy or load_policy()

    def check(self, action_type: str, risk_level: str, exe: str | None = None) -> str:
        # allowed_actions
        if action_type not in self.policy.get("allowed_actions", []):
            return "deny"

        # risk policy
        risk_decision = self.policy.get("risk_policy", {}).get(risk_level, "deny")
        if risk_decision == "deny":
            return "deny"
        if risk_decision == "ask":
            # extra check: allowed_processes if applies
            if exe:
                allowed = [p.lower() for p in self.policy.get("allowed_processes", [])]
                if exe.lower() not in allowed:
                    return "deny"
            return "ask"

        return "allow"