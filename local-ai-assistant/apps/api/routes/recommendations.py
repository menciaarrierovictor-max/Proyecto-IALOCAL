from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime, timedelta

from apps.core.gatekeeper import Gatekeeper
from apps.core.recommender import generate_recommendations
from apps.core.recommendation_store import add_feedback, snooze, list_feedback
from apps.core.consent import consent_message

from apps.executors.powershell_executor import build_command, run
from apps.core.policy import get_app_path
from apps.core.memory_sqlite import audit

router = APIRouter()
gk = Gatekeeper()


# -------------------- RECOMMENDATIONS --------------------
@router.get("")
def get_recommendations():
    recs = generate_recommendations(gk)
    return {
        "items": [
            {
                "rec_id": r.rec_id,
                "priority": r.priority,
                "category": r.category,
                "expires_at": r.expires_at,
                "spec": r.spec,
                "consent_text": r.consent_text,
            }
            for r in recs
        ]
    }


# -------------------- FEEDBACK --------------------
class FeedbackRequest(BaseModel):
    rec_id: str
    action_type: str
    exe: Optional[str] = None
    outcome: str  # accepted / rejected / snoozed / executed
    note: Optional[str] = None
    snooze_minutes: int = 30


@router.post("/feedback")
def feedback(req: FeedbackRequest):
    add_feedback(req.rec_id, req.action_type, req.exe, req.outcome, req.note)

    if req.outcome == "snoozed" and req.exe:
        key = f"{req.action_type}:{req.exe.lower()}"
        until = (datetime.utcnow() + timedelta(minutes=req.snooze_minutes)).isoformat(timespec="seconds")
        snooze(key, until)
        return {"status": "ok", "snoozed_until": until}

    return {"status": "ok"}


@router.get("/feedback")
def feedback_list(limit: int = 50):
    return {"items": list_feedback(limit=limit)}


# -------------------- DEMO --------------------
@router.get("/demo")
def demo():
    spec = {
        "risk_level": "R1",
        "action_type": "open_app",
        "change_summary": "Voy a abrir steam.exe.",
        "method_steps": [
            "Usaré PowerShell con Start-Process (plantilla segura).",
            "Solo abriré el ejecutable permitido: steam.exe.",
        ],
        "reason_signals": ["Demo: recomendación de prueba."],
        "rollback": None,
        "data_not_access": [
            "No tocaré carpetas del sistema",
            "No tocaré registro/servicios/drivers",
            "No leeré contenido personal",
        ],
        "targets": {"exe": "steam.exe", "path": None},
    }
    return {
        "items": [
            {
                "rec_id": "demo-001",
                "priority": 10,
                "category": "demo",
                "expires_at": "never",
                "spec": spec,
                "consent_text": consent_message(spec),
            }
        ]
    }


# -------------------- ONE-SHOT ACT (execute + feedback) --------------------
class ActRequest(BaseModel):
    rec_id: str
    action_type: str
    exe: str
    risk_level: str = "R1"
    reason_signals: List[str] = Field(default_factory=list)

    decision: str  # allow_once | allow_always | deny
    path: Optional[str] = None

    # feedback
    outcome: str = "executed"  # executed / rejected / snoozed / accepted
    note: Optional[str] = None
    snooze_minutes: int = 30


@router.post("/act")
def act(req: ActRequest):
    # Resolver path desde policy si no viene
    if req.path is None:
        p = get_app_path(req.exe)
        if p:
            req.path = p

    # Gatekeeper (mismo criterio que actions)
    gk_decision = gk.check(req.action_type, req.risk_level, exe=req.exe)
    if gk_decision == "deny":
        add_feedback(req.rec_id, req.action_type, req.exe, "rejected", note="policy_denied")
        audit(
            "blocked",
            {
                "action_id": req.rec_id,
                "action_type": req.action_type,
                "risk_level": req.risk_level,
                "targets": {"exe": req.exe, "path": req.path},
                "reason": req.reason_signals,
                "result": {"reason": "policy_denied"},
            },
        )
        return {"status": "blocked", "reason": "policy_denied"}

    # Si el usuario no permite, registramos feedback y listo
    if req.decision not in ("allow_once", "allow_always"):
        add_feedback(req.rec_id, req.action_type, req.exe, "rejected", note=req.note or "user_denied")
        return {"status": "cancelled"}

    # Ejecutar con plantillas (PowerShell)
    try:
        ps_cmd = build_command(req.action_type, {"exe": req.exe, "path": req.path})
        code, out, err = run(ps_cmd)

        audit(
            "execute",
            {
                "action_id": req.rec_id,
                "action_type": req.action_type,
                "risk_level": req.risk_level,
                "targets": {"exe": req.exe, "path": req.path},
                "reason": req.reason_signals,
                "result": {
                    "exit_code": code,
                    "stdout": out,
                    "stderr": err,
                    "ps_command": ps_cmd,
                    "decision": req.decision,
                },
            },
        )

        # Feedback
        add_feedback(req.rec_id, req.action_type, req.exe, req.outcome, note=req.note)

        # Snooze opcional
        if req.outcome == "snoozed":
            key = f"{req.action_type}:{req.exe.lower()}"
            until = (datetime.utcnow() + timedelta(minutes=req.snooze_minutes)).isoformat(timespec="seconds")
            snooze(key, until)
            return {
                "status": "executed",
                "exit_code": code,
                "stdout": out,
                "stderr": err,
                "snoozed_until": until,
            }

        return {"status": "executed", "exit_code": code, "stdout": out, "stderr": err}

    except Exception as e:
        audit(
            "error",
            {
                "action_id": req.rec_id,
                "action_type": req.action_type,
                "risk_level": req.risk_level,
                "targets": {"exe": req.exe, "path": req.path},
                "reason": req.reason_signals,
                "result": {"error": str(e), "decision": req.decision},
            },
        )
        add_feedback(req.rec_id, req.action_type, req.exe, "rejected", note=f"error:{e}")
        return {"status": "error", "error": str(e)}