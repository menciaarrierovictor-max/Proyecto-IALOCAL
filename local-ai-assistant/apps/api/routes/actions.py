from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union

from apps.core.gatekeeper import Gatekeeper
from apps.core.consent import consent_message
from apps.core.memory_sqlite import (
    get_allow_always,
    save_allow_always,
    audit,
    list_consents,
    revoke_consent,
    revoke_all_consents,
)
from apps.executors.powershell_executor import build_command, run
from apps.core.policy import get_app_path

router = APIRouter()
gk = Gatekeeper()


# -------------------- SCHEMAS: CONSENTS --------------------
class RevokeRequest(BaseModel):
    action_type: str
    exe: str


# -------------------- ENDPOINTS: CONSENTS --------------------
@router.get("/consents")
def consents():
    return {"items": list_consents()}


@router.delete("/consents")
def revoke(req: RevokeRequest):
    n = revoke_consent(req.action_type, req.exe)
    return {"revoked": n}


@router.delete("/consents/all")
def revoke_all():
    n = revoke_all_consents()
    return {"revoked": n}


# -------------------- SCHEMAS: DRY RUN --------------------
class DryRunRequest(BaseModel):
    action_type: str
    exe: str
    risk_level: str = "R1"
    reason_signals: List[str] = Field(default_factory=list)
    path: Optional[str] = None  # opcional para VSCode


# -------------------- SCHEMAS: PROPOSE / EXECUTE --------------------
class ProposeRequest(BaseModel):
    action_type: str
    exe: str
    risk_level: str = "R1"
    reason_signals: List[str] = Field(default_factory=list)
    path: Optional[str] = None  # opcional para open_app


class ExecuteRequest(BaseModel):
    action_type: str
    exe: str
    risk_level: str = "R1"
    reason_signals: List[str] = Field(default_factory=list)
    path: Optional[str] = None  # opcional para open_app
    decision: str  # "allow_once" | "allow_always" | "deny"


# -------------------- HELPERS --------------------
def _build_spec(req: Union[ProposeRequest, ExecuteRequest, DryRunRequest]) -> Dict[str, Any]:
    is_close = req.action_type == "close_app"
    is_open = req.action_type == "open_app"

    spec: Dict[str, Any] = {
        "risk_level": req.risk_level,
        "change_summary": f"Voy a {'cerrar' if is_close else 'abrir'} {req.exe}.",
        "method_steps": (
            [
                f"Usaré PowerShell con una plantilla segura para {req.action_type}.",
                f"Solo operaré sobre el ejecutable permitido: {req.exe}.",
                "No forzaré cierres ni haré cambios permanentes sin otra confirmación.",
            ]
            if is_close
            else [
                "Usaré PowerShell con Start-Process (plantilla segura).",
                f"Solo abriré el ejecutable permitido: {req.exe}.",
                "Si hace falta, puedo usar una ruta específica (whitelisted) para abrir la app.",
            ]
            if is_open
            else [
                "Usaré PowerShell con una plantilla segura.",
                "No haré cambios permanentes sin otra confirmación.",
            ]
        ),
        "reason_signals": req.reason_signals or ["Solicitud del usuario o condición del sistema."],
        "rollback": "Puedo volver a abrir la app si la cierras." if is_close else None,
        "data_not_access": [
            "No tocaré carpetas del sistema (C:\\Windows, Program Files, AppData, etc.)",
            "No tocaré registro de Windows, servicios, drivers ni configuración de seguridad",
            "No leeré contenido personal (archivos, historial, portapapeles)",
        ],
    }

    if getattr(req, "path", None):
        spec["method_steps"].insert(2, f"Usaré ruta específica: {req.path}")

    return spec


# -------------------- ENDPOINT: DRY RUN --------------------
@router.post("/dry-run")
def dry_run(req: DryRunRequest):
    gk_decision = gk.check(req.action_type, req.risk_level, exe=req.exe)
    spec = _build_spec(req)
    consent_text = consent_message(spec)

    if gk_decision == "deny":
        audit(
            "blocked",
            {
                "action_id": None,
                "action_type": req.action_type,
                "risk_level": req.risk_level,
                "targets": {"exe": req.exe, "path": req.path},
                "reason": req.reason_signals,
                "result": {"reason": "policy_denied"},
            },
        )
        return {"status": "blocked", "reason": "policy_denied", "consent_text": consent_text}

    if req.path is None:
        p = get_app_path(req.exe)
        if p:
            req.path = p

    ps_cmd = build_command(req.action_type, {"exe": req.exe, "path": req.path})

    audit(
        "dry_run",
        {
            "action_id": None,
            "action_type": req.action_type,
            "risk_level": req.risk_level,
            "targets": {"exe": req.exe, "path": req.path},
            "reason": req.reason_signals,
            "result": {"ps_command": ps_cmd},
        },
    )

    return {"status": "ok", "ps_command": ps_cmd, "consent_text": consent_text}


# -------------------- ROUTE: PROPOSE --------------------
@router.post("/propose")
def propose(req: ProposeRequest):
    decision = gk.check(req.action_type, req.risk_level, exe=req.exe)
    spec = _build_spec(req)

    audit(
        "propose",
        {
            "action_id": None,
            "action_type": req.action_type,
            "risk_level": req.risk_level,
            "targets": {"exe": req.exe, "path": req.path},
            "reason": req.reason_signals,
            "result": {"decision": decision},
        },
    )

    consent_text = consent_message(spec) if decision == "ask" else None
    return {"decision": decision, "spec": spec, "consent_text": consent_text}


# -------------------- ROUTE: EXECUTE --------------------
@router.post("/execute")
def execute(req: ExecuteRequest):
    if req.path is None:
        p = get_app_path(req.exe)
        if p:
            req.path = p

    gk_decision = gk.check(req.action_type, req.risk_level, exe=req.exe)

    spec = _build_spec(req)
    consent_text = consent_message(spec)

    # 1) Policy bloquea
    if gk_decision == "deny":
        audit(
            "blocked",
            {
                "action_id": None,
                "action_type": req.action_type,
                "risk_level": req.risk_level,
                "targets": {"exe": req.exe, "path": req.path},
                "reason": req.reason_signals,
                "result": {"reason": "policy_denied"},
            },
        )
        return {"status": "blocked", "reason": "policy_denied", "consent_text": consent_text}

    # 2) Si ya hay allow_always por app concreta + acción, ejecutar directo
    if get_allow_always(req.action_type, req.exe):
        try:
            ps_cmd = build_command(req.action_type, {"exe": req.exe, "path": req.path})
            code, out, err = run(ps_cmd)

            audit(
                "execute",
                {
                    "action_id": None,
                    "action_type": req.action_type,
                    "risk_level": req.risk_level,
                    "targets": {"exe": req.exe, "path": req.path},
                    "reason": req.reason_signals,
                    "result": {"exit_code": code, "stdout": out, "stderr": err, "ps_command": ps_cmd},
                },
            )
            return {"status": "executed", "exit_code": code, "stdout": out, "stderr": err}
        except Exception as e:
            audit(
                "error",
                {
                    "action_id": None,
                    "action_type": req.action_type,
                    "risk_level": req.risk_level,
                    "targets": {"exe": req.exe, "path": req.path},
                    "reason": req.reason_signals,
                    "result": {"error": str(e)},
                },
            )
            return {"status": "error", "error": str(e), "consent_text": consent_text}

    # 3) Si no hay allow_always, exige decisión explícita
    if req.decision not in ("allow_once", "allow_always"):
        return {"status": "needs_consent", "consent_text": consent_text}

    # 4) Si allow_always, guardarlo por app concreta + acción
    if req.decision == "allow_always":
        save_allow_always(req.action_type, req.exe, note="User allowed always for this app/action.")

    # 5) Ejecutar con plantilla PowerShell
    try:
        ps_cmd = build_command(req.action_type, {"exe": req.exe, "path": req.path})
        code, out, err = run(ps_cmd)

        audit(
            "execute",
            {
                "action_id": None,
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

        return {"status": "executed", "exit_code": code, "stdout": out, "stderr": err}
    except Exception as e:
        audit(
            "error",
            {
                "action_id": None,
                "action_type": req.action_type,
                "risk_level": req.risk_level,
                "targets": {"exe": req.exe, "path": req.path},
                "reason": req.reason_signals,
                "result": {"error": str(e), "decision": req.decision},
            },
        )
        return {"status": "error", "error": str(e), "consent_text": consent_text}