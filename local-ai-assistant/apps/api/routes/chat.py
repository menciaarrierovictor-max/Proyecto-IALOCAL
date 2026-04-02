from __future__ import annotations
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from apps.agent.orchestrator import LocalAgent
from apps.api.routes.system import snapshot
from apps.api.routes.anomalies import check, check_and_recommend
from apps.db.chat_store import (
    add_message,
    create_session,
    delete_session,
    get_messages,
    get_session,
    list_sessions,
    update_session_title,
)
from apps.tools.file_tools import (
    organize_folder_by_type,
    make_directory,
    create_text_file,
    move_file_to,
    rename_file_to,
    delete_file,
    group_txt_into_folder,
    group_folders_into_folder,
)

router = APIRouter()

AGENT_SESSIONS: dict[str, LocalAgent] = {}
PENDING_CONFIRMATIONS: dict[str, dict[str, Any]] = {}


def _get_or_create_agent(session_id: str) -> LocalAgent:
    if session_id not in AGENT_SESSIONS:
        AGENT_SESSIONS[session_id] = LocalAgent()
    return AGENT_SESSIONS[session_id]


def _clear_agent_pending_state(session_id: str) -> None:
    agent = _get_or_create_agent(session_id)
    agent.memory["pending_clarification"] = None
    agent.memory["pending_data"] = {}
    agent.memory["pending_confirmation"] = None


def _clear_session_runtime_state(session_id: str) -> None:
    AGENT_SESSIONS.pop(session_id, None)

    tokens_to_remove = [
        token
        for token, pending in PENDING_CONFIRMATIONS.items()
        if pending.get("session_id") == session_id
    ]

    for token in tokens_to_remove:
        PENDING_CONFIRMATIONS.pop(token, None)


def _delete_session_from_store(session_id: str) -> bool:
    return delete_session(session_id)


class CreateSessionRequest(BaseModel):
    title: str = Field(default="Nueva conversación")


class ChatRequest(BaseModel):
    message: str
    session_id: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    reply: str
    action: str
    target_path: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: bool = False
    risk_level: str = "none"
    confirmation_token: str | None = None


class ConfirmRequest(BaseModel):
    confirmation_token: str
    confirmed: bool
    session_id: str = Field(..., min_length=1)


class ConfirmResponse(BaseModel):
    ok: bool
    reply: str
    action: str | None = None
    executed: bool = False
    result: dict[str, Any] = Field(default_factory=dict)


def _safe_name(path_str: str | None, fallback: str = "elemento") -> str:
    if not path_str:
        return fallback
    return Path(path_str).name or path_str


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    replacements = {
        "á": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def _normalize_action(action: str) -> str:
    mapping = {
        "make_dir_awaiting_confirmation": "make_dir",
        "make_dir_with_txt_awaiting_confirmation": "make_dir_with_txt",
        "make_dir_awaiting_strong_confirmation": "make_dir",
        "make_dir_with_txt_awaiting_strong_confirmation": "make_dir_with_txt",
        "move_file_awaiting_confirmation": "move_file",
        "move_file_awaiting_strong_confirmation": "move_file",
        "rename_file_awaiting_confirmation": "rename_file",
        "rename_file_awaiting_strong_confirmation": "rename_file",
        "delete_file_awaiting_confirmation": "delete_file",
        "delete_file_awaiting_strong_confirmation": "delete_file",
        "group_txt_into_folder_awaiting_confirmation": "group_txt_into_folder",
        "group_txt_into_folder_awaiting_strong_confirmation": "group_txt_into_folder",
        "group_folders_into_folder_awaiting_confirmation": "group_folders_into_folder",
        "group_folders_into_folder_awaiting_strong_confirmation": "group_folders_into_folder",
        "organize_folder_awaiting_confirmation": "organize_folder",
        "organize_folder_awaiting_strong_confirmation": "organize_folder",
    }
    return mapping.get(action, action)


def _is_confirmation_pending_action(action: str) -> bool:
    return action.endswith("_awaiting_confirmation") or action.endswith(
        "_awaiting_strong_confirmation"
    )


def _get_action_risk_level(action: str) -> str:
    if action in {
        "small_talk",
        "memory_answer",
        "unknown",
        "read_text_file",
        "list_directory",
        "list_txt_names",
        "list_folder_names",
        "clarify_read_text_file_location",
        "clarify_read_text_file_name",
        "clarify_self_improve_confirmation",
        "clarify_fuzzy_file_choice",
        "clarify_apply_improvement_confirmation",
        "clarify_medium_risk_confirmation",
        "clarify_high_risk_confirmation",
        "clarify_reference_rename_name",
        "clarify_reference_move_destination",
        "fuzzy_file_choice_cancelled",
        "self_review",
        "self_improve",
        "self_improve_confirmed",
        "self_improve_cancelled",
        "guide_improvement",
        "guide_improvement_missing",
        "propose_changes",
        "propose_changes_missing",
        "apply_prepared_improvement",
        "apply_prepared_improvement_missing",
        "apply_improvement_confirmed",
        "apply_improvement_cancelled",
        "conversation_bookmark_saved",
        "conversation_bookmark_loaded",
        "conversation_bookmark_missing",
        "local_dev_help",
        "generated_code_help",
        "action_confirmed_medium",
        "action_confirmed_high",
        "action_cancelled_medium",
        "action_cancelled_high",
        "system_snapshot",
        "check_anomalies",
        "check_anomalies_with_recommendation",
    }:
        return "none"

    normalized = _normalize_action(action)

    if normalized in {"make_dir", "make_dir_with_txt"}:
        return "low"

    if normalized in {"move_file", "rename_file", "group_txt_into_folder"}:
        return "medium"

    if normalized in {"delete_file", "organize_folder", "group_folders_into_folder"}:
        return "high"

    return "none"


def _store_pending_result(result, session_id: str) -> str | None:
    if not _is_confirmation_pending_action(result.action):
        return None

    token = str(uuid4())
    PENDING_CONFIRMATIONS[token] = {
        "session_id": session_id,
        "action": _normalize_action(result.action),
        "raw_action": result.action,
        "target_path": result.target_path,
        "details": result.details or {},
        "policy_decision": getattr(result.policy, "decision", "allow"),
        "policy_reason": getattr(result.policy, "reason", ""),
    }
    return token


def _execute_action(
    action: str,
    target_path: str | None,
    details: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    action = _normalize_action(action)

    if action == "organize_folder" and target_path:
        prefs = details.get("effective_rules", {})
        executed = organize_folder_by_type(
            target_path,
            dry_run=False,
            preferences=prefs,
        )
        moved = executed.get("moved_count", 0)
        skipped = executed.get("skipped_count", 0)
        reply = (
            f"He terminado de organizar la carpeta. "
            f"Movidos: {moved}. Omitidos: {skipped}."
        )
        return reply, executed

    if action == "make_dir" and target_path:
        executed = make_directory(target_path, dry_run=False)
        name = _safe_name(target_path, "nueva carpeta")
        reply = f"He creado la carpeta '{name}'."
        return reply, executed

    if action == "make_dir_with_txt" and target_path:
        extra = details.get("extra", {})
        preview = details.get("preview", {})
        file_path = extra.get("file_path") or preview.get("file_path")

        if not file_path:
            raise HTTPException(
                status_code=400,
                detail="Falta la ruta interna del archivo de texto.",
            )

        make_directory(target_path, dry_run=False)
        executed = create_text_file(
            file_path,
            content=details.get("content", ""),
            dry_run=False,
        )
        folder_name = _safe_name(target_path, "nueva carpeta")
        txt_name = _safe_name(file_path, "archivo de texto")
        reply = f"He creado la carpeta '{folder_name}' y el archivo '{txt_name}'."
        return reply, executed

    if action == "move_file" and target_path:
        extra = details.get("extra", {})
        preview = details.get("preview", {})
        destination_path = extra.get("destination_path") or preview.get(
            "destination_path"
        )

        if not destination_path:
            raise HTTPException(
                status_code=400,
                detail="Falta la ruta de destino para mover el archivo.",
            )

        executed = move_file_to(
            target_path,
            destination_path,
            dry_run=False,
        )
        src = _safe_name(target_path, "archivo")
        dst_folder = Path(destination_path).parent.name or "destino"
        reply = f"He movido '{src}' a '{dst_folder}'."
        return reply, executed

    if action == "rename_file" and target_path:
        new_name = details.get("new_name")
        if not new_name:
            extra = details.get("extra", {})
            preview = details.get("preview", {})
            destination_path = extra.get("destination_path") or preview.get(
                "destination_path"
            )
            if destination_path:
                new_name = Path(destination_path).name

        if not new_name:
            raise HTTPException(
                status_code=400,
                detail="Falta el nuevo nombre para renombrar el archivo.",
            )

        executed = rename_file_to(
            target_path,
            new_name,
            dry_run=False,
        )
        src = _safe_name(target_path, "archivo")
        reply = f"He renombrado '{src}' a '{new_name}'."
        return reply, executed

    if action == "delete_file" and target_path:
        executed = delete_file(target_path, dry_run=False)
        name = _safe_name(target_path, "elemento")

        if executed.get("is_dir"):
            reply = f"He enviado la carpeta '{name}' a la papelera."
        else:
            reply = f"He enviado '{name}' a la papelera."

        return reply, executed

    if action == "group_txt_into_folder" and target_path:
        destination_folder_name = (
            details.get("destination_folder_name")
            or details.get("extra", {}).get("destination_folder_name")
            or details.get("preview", {}).get("destination_folder_name")
        )

        if not destination_folder_name:
            raise HTTPException(
                status_code=400,
                detail="Falta el nombre de la carpeta destino para los archivos .txt.",
            )

        executed = group_txt_into_folder(
            target_path,
            destination_folder_name,
            dry_run=False,
        )
        reply = (
            f"He movido {executed.get('moved_count', 0)} archivo(s) .txt "
            f"a la carpeta '{destination_folder_name}'."
        )
        return reply, executed

    if action == "group_folders_into_folder" and target_path:
        destination_folder_name = (
            details.get("destination_folder_name")
            or details.get("extra", {}).get("destination_folder_name")
            or details.get("preview", {}).get("destination_folder_name")
        )

        if not destination_folder_name:
            raise HTTPException(
                status_code=400,
                detail="Falta el nombre de la carpeta destino para agrupar carpetas.",
            )

        executed = group_folders_into_folder(
            target_path,
            destination_folder_name,
            dry_run=False,
        )
        reply = (
            f"He movido {executed.get('moved_count', 0)} carpeta(s) "
            f"dentro de '{destination_folder_name}'."
        )
        return reply, executed

    raise HTTPException(
        status_code=400,
        detail=f"La acción '{action}' no está conectada para ejecución final.",
    )


def _try_system_or_anomaly_request(message: str) -> ChatResponse | None:
    lowered = _normalize_text(message)

    system_phrases = [
        "analiza mi pc",
        "analiza el pc",
        "revisa mi pc",
        "revisa el pc",
        "como esta mi pc",
        "como va mi pc",
        "mirame cpu y ram",
        "mira cpu y ram",
        "rendimiento del pc",
        "estado del sistema",
        "revisa el sistema",
        "snapshot del sistema",
    ]

    anomaly_phrases = [
        "hay alguna anomalia",
        "hay anomalias",
        "revisa anomalias",
        "detecta anomalias",
        "detecta algo raro",
        "hay algo raro",
        "mira si hay anomalias",
        "comprueba anomalias",
    ]

    anomaly_recommendation_phrases = [
        "revisa anomalias y recomiendame",
        "si hay anomalias recomiendame algo",
        "detecta anomalias y recomendame algo",
        "analiza mi pc y recomiendame algo",
    ]

    if any(phrase in lowered for phrase in anomaly_recommendation_phrases):
        data = check_and_recommend(use="p99", write=True)

        check_data = data.get("check", {})
        recommendation = data.get("recommendation")

        if data.get("status") != "ok":
            return ChatResponse(
                reply=f"No he podido revisar anomalías: {data.get('error', 'error desconocido')}",
                action="check_anomalies_with_recommendation",
                details=data,
                requires_confirmation=False,
                risk_level="none",
                confirmation_token=None,
            )

        if not data.get("is_anomaly"):
            snapshot_data = check_data.get("snapshot", {})
            return ChatResponse(
                reply=(
                    "He revisado el sistema y no detecto una anomalía ahora mismo.\n"
                    f"CPU: {snapshot_data.get('cpu', 'N/D')}% · "
                    f"RAM: {snapshot_data.get('ram', 'N/D')}%"
                ),
                action="check_anomalies_with_recommendation",
                details=data,
                requires_confirmation=False,
                risk_level="none",
                confirmation_token=None,
            )

        if recommendation:
            top_exe = (
                recommendation.get("spec", {})
                .get("targets", {})
                .get("exe")
            )

            mse = check_data.get("mse", "N/D")
            threshold = check_data.get("threshold", "N/D")

            mse_text = f"{mse:.4f}" if isinstance(mse, (int, float)) else str(mse)
            threshold_text = (
                f"{threshold:.4f}"
                if isinstance(threshold, (int, float))
                else str(threshold)
            )

            return ChatResponse(
                reply=(
                    "He detectado una anomalía en el sistema.\n"
                    f"MSE: {mse_text} · "
                    f"Umbral: {threshold_text}\n"
                    + (
                        f"Te recomendaría revisar o cerrar '{top_exe}'."
                        if top_exe
                        else "Tengo una recomendación preparada."
                    )
                ),
                action="check_anomalies_with_recommendation",
                details=data,
                requires_confirmation=False,
                risk_level="none",
                confirmation_token=None,
            )

        return ChatResponse(
            reply=(
                "He detectado una anomalía, pero no tengo una recomendación accionable segura ahora mismo."
            ),
            action="check_anomalies_with_recommendation",
            details=data,
            requires_confirmation=False,
            risk_level="none",
            confirmation_token=None,
        )

    if any(phrase in lowered for phrase in anomaly_phrases):
        data = check(use="p99", write=True)

        if data.get("status") != "ok":
            return ChatResponse(
                reply=f"No he podido revisar anomalías: {data.get('error', 'error desconocido')}",
                action="check_anomalies",
                details=data,
                requires_confirmation=False,
                risk_level="none",
                confirmation_token=None,
            )

        snapshot_data = data.get("snapshot", {})

        mse = data.get("mse", "N/D")
        threshold = data.get("threshold", "N/D")

        mse_text = f"{mse:.4f}" if isinstance(mse, (int, float)) else str(mse)
        threshold_text = (
            f"{threshold:.4f}" if isinstance(threshold, (int, float)) else str(threshold)
        )

        if data.get("is_anomaly"):
            reply = (
                "Sí, detecto una posible anomalía en este momento.\n"
                f"MSE: {mse_text} · "
                f"Umbral: {threshold_text}\n"
                f"CPU: {snapshot_data.get('cpu', 'N/D')}% · "
                f"RAM: {snapshot_data.get('ram', 'N/D')}%\n"
                f"Proceso destacado: {snapshot_data.get('top_exe') or 'N/D'}"
            )
        else:
            reply = (
                "He revisado anomalías y ahora mismo no detecto nada especialmente raro.\n"
                f"MSE: {mse_text} · "
                f"Umbral: {threshold_text}\n"
                f"CPU: {snapshot_data.get('cpu', 'N/D')}% · "
                f"RAM: {snapshot_data.get('ram', 'N/D')}%"
            )

        return ChatResponse(
            reply=reply,
            action="check_anomalies",
            details=data,
            requires_confirmation=False,
            risk_level="none",
            confirmation_token=None,
        )

    if any(phrase in lowered for phrase in system_phrases):
        data = snapshot()
        cpu = data.get("cpu_percent")
        ram = data.get("ram_percent")
        battery = data.get("battery_percent")
        on_ac = data.get("on_ac_power")

        battery_text = "N/D"
        if battery is not None:
            battery_text = f"{battery}%"

        ac_text = "N/D"
        if on_ac is True:
            ac_text = "Sí"
        elif on_ac is False:
            ac_text = "No"

        return ChatResponse(
            reply=(
                "He revisado el estado actual del sistema.\n"
                f"CPU: {cpu}%\n"
                f"RAM: {ram}%\n"
                f"Batería: {battery_text}\n"
                f"Conectado a corriente: {ac_text}"
            ),
            action="system_snapshot",
            details=data,
            requires_confirmation=False,
            risk_level="none",
            confirmation_token=None,
        )

    return None


def _save_user_message(session_id: str, text: str) -> None:
    add_message(
        session_id=session_id,
        role="user",
        text=text,
    )


def _save_assistant_message(
    session_id: str,
    response: ChatResponse,
) -> None:
    add_message(
        session_id=session_id,
        role="assistant",
        text=response.reply,
        action=response.action,
        risk_level=response.risk_level,
        requires_confirmation=response.requires_confirmation,
        confirmation_token=response.confirmation_token,
        details={
            "target_path": response.target_path,
            **(response.details or {}),
        },
    )


def _ensure_session_exists(session_id: str) -> dict:
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return session


def _maybe_autorename_session(session_id: str, user_text: str) -> None:
    session = get_session(session_id)
    if not session:
        return

    if session["title"] != "Nueva conversación":
        return

    messages = get_messages(session_id)
    user_messages = [m for m in messages if m["role"] == "user"]

    if len(user_messages) == 1:
        new_title = user_text.strip()[:40]
        if new_title:
            update_session_title(session_id, new_title)


@router.get("/sessions")
def api_list_sessions():
    return {"sessions": list_sessions()}


@router.post("/sessions")
def api_create_session(payload: CreateSessionRequest):
    return create_session(payload.title)


@router.get("/sessions/{session_id}")
def api_get_session(session_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")

    messages = get_messages(session_id)

    return {
        "session": session,
        "messages": messages,
    }


@router.delete("/sessions/{session_id}")
def api_delete_session(session_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")

    deleted = _delete_session_from_store(session_id)
    if deleted is False:
        raise HTTPException(
            status_code=404,
            detail="No se pudo borrar la sesión o ya no existe.",
        )

    _clear_session_runtime_state(session_id)

    return {
        "ok": True,
        "deleted_session_id": session_id,
    }


@router.post("/message", response_model=ChatResponse)
def chat_message(payload: ChatRequest):
    _ensure_session_exists(payload.session_id)

    user_text = payload.message.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Mensaje vacío")

    _save_user_message(payload.session_id, user_text)

    system_response = _try_system_or_anomaly_request(user_text)
    if system_response is not None:
        _save_assistant_message(payload.session_id, system_response)
        _maybe_autorename_session(payload.session_id, user_text)
        return system_response

    agent = _get_or_create_agent(payload.session_id)

    result = agent.handle(user_text)
    normalized_action = _normalize_action(result.action)
    risk_level = _get_action_risk_level(result.action)

    if getattr(result.policy, "decision", "allow") == "deny":
        response = ChatResponse(
            reply="He bloqueado esa acción por seguridad.",
            action=normalized_action,
            target_path=result.target_path,
            details=result.details or {},
            requires_confirmation=False,
            risk_level="none",
            confirmation_token=None,
        )
        _save_assistant_message(payload.session_id, response)
        _maybe_autorename_session(payload.session_id, user_text)
        return response

    confirmation_token = _store_pending_result(result, payload.session_id)

    response = ChatResponse(
        reply=result.message,
        action=normalized_action,
        target_path=result.target_path,
        details=result.details or {},
        requires_confirmation=confirmation_token is not None,
        risk_level=risk_level,
        confirmation_token=confirmation_token,
    )

    _save_assistant_message(payload.session_id, response)
    _maybe_autorename_session(payload.session_id, user_text)

    return response


@router.post("/confirm", response_model=ConfirmResponse)
def chat_confirm(payload: ConfirmRequest):
    _ensure_session_exists(payload.session_id)

    pending = PENDING_CONFIRMATIONS.get(payload.confirmation_token)

    if not pending:
        raise HTTPException(
            status_code=404,
            detail="No existe una acción pendiente para ese token o ya fue usada.",
        )

    pending_session_id = pending.get("session_id")
    if pending_session_id != payload.session_id:
        raise HTTPException(
            status_code=403,
            detail="Ese token no pertenece a esta sesión de chat.",
        )

    if not payload.confirmed:
        PENDING_CONFIRMATIONS.pop(payload.confirmation_token, None)
        _clear_agent_pending_state(payload.session_id)

        response = ConfirmResponse(
            ok=True,
            reply="Vale, no hago cambios.",
            action=pending.get("action"),
            executed=False,
            result={},
        )

        add_message(
            session_id=payload.session_id,
            role="assistant",
            text=response.reply,
            action=response.action,
            risk_level="none",
            requires_confirmation=False,
            confirmation_token=None,
            details={"executed": False, "cancelled": True},
        )

        return response

    if pending.get("policy_decision") == "deny":
        PENDING_CONFIRMATIONS.pop(payload.confirmation_token, None)
        _clear_agent_pending_state(payload.session_id)

        response = ConfirmResponse(
            ok=False,
            reply="No puedo ejecutar esa acción por una restricción de seguridad.",
            action=pending.get("action"),
            executed=False,
            result={},
        )

        add_message(
            session_id=payload.session_id,
            role="assistant",
            text=response.reply,
            action=response.action,
            risk_level="none",
            requires_confirmation=False,
            confirmation_token=None,
            details={"executed": False, "denied": True},
        )

        return response

    action = _normalize_action(pending.get("action", ""))
    target_path = pending.get("target_path")
    details = pending.get("details", {}) or {}

    reply, executed = _execute_action(
        action=action,
        target_path=target_path,
        details=details,
    )

    PENDING_CONFIRMATIONS.pop(payload.confirmation_token, None)
    _clear_agent_pending_state(payload.session_id)

    response = ConfirmResponse(
        ok=True,
        reply=reply,
        action=action,
        executed=True,
        result=executed or {},
    )

    add_message(
        session_id=payload.session_id,
        role="assistant",
        text=response.reply,
        action=response.action,
        risk_level="none",
        requires_confirmation=False,
        confirmation_token=None,
        details={
            "executed": True,
            "result": executed or {},
        },
    )

    return response