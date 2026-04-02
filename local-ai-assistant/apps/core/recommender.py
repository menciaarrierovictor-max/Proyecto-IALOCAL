from dataclasses import dataclass
from typing import Any, Dict, List
from datetime import datetime, timedelta
import uuid

from apps.core.gatekeeper import Gatekeeper
from apps.core.consent import consent_message
from apps.core.recommendation_store import is_snoozed
from apps.core.tools.system_tools import system_snapshot
from apps.core.snapshot_buffer import SnapshotBuffer
from apps.ml.infer_ranker import scorer

# Buffer global (MVP): mantiene últimos snapshots para promedios y “sostenido”
_buffer = SnapshotBuffer(maxlen=6)


@dataclass
class Recommendation:
    rec_id: str
    priority: int
    category: str
    spec: Dict[str, Any]
    consent_text: str
    expires_at: str


def _safe_score(action_type: str, exe: str) -> float:
    """
    Devuelve score 0..1 si hay modelo y vocab.
    Si no, devuelve 0.5 (neutral).
    """
    try:
        s = scorer.score(action_type, exe)
        return 0.5 if s is None else float(s)
    except Exception:
        return 0.5


def _priority_from_score(base: int, score: float) -> int:
    """
    Mapea score 0..1 a un multiplicador estable.
    score=0.5 => ~base
    """
    # multiplier in [0.6, 1.4] aprox
    mult = 0.6 + 0.8 * score
    return max(1, int(base * mult))


def _build_action_spec(
    action_type: str,
    exe: str,
    risk_level: str,
    reason_signals: List[str],
) -> Dict[str, Any]:
    is_close = action_type == "close_app"
    is_open = action_type == "open_app"

    return {
        "risk_level": risk_level,
        "action_type": action_type,
        "change_summary": f"Voy a {'cerrar' if is_close else 'abrir'} {exe}.",
        "method_steps": (
            [
                f"Usaré PowerShell con una plantilla segura para {action_type}.",
                f"Solo operaré sobre el ejecutable permitido: {exe}.",
                "No forzaré cierres ni haré cambios permanentes sin otra confirmación.",
            ]
            if is_close
            else [
                "Usaré PowerShell con Start-Process (plantilla segura).",
                f"Solo abriré el ejecutable permitido: {exe}.",
            ]
            if is_open
            else ["Acción segura controlada por plantillas."]
        ),
        "reason_signals": reason_signals,
        "rollback": "Puedo volver a abrir la app si la cierras." if is_close else None,
        "data_not_access": [
            "No tocaré carpetas del sistema (C:\\Windows, Program Files, AppData, etc.)",
            "No tocaré registro de Windows, servicios, drivers ni configuración de seguridad",
            "No leeré contenido personal (archivos, historial, portapapeles)",
        ],
        "targets": {"exe": exe},
    }


def generate_recommendations(gk: Gatekeeper) -> List[Recommendation]:
    # 1) Toma snapshot y mételo al buffer
    snap = system_snapshot(top_n=5)
    _buffer.add(snap)

    # 2) Métricas actuales y promedios sostenidos
    cpu_now = float(snap.get("cpu_percent", 0.0))
    ram_now = float(snap.get("ram_percent", 0.0))
    top_procs = snap.get("top_processes", []) or []

    cpu_avg = _buffer.mean("cpu_percent")
    ram_avg = _buffer.mean("ram_percent")
    samples = len(_buffer.items())

    now = datetime.utcnow()
    recs: List[Recommendation] = []

    # ---------------- Regla 1: CPU sostenida alta -> sugerir close_app del top proceso permitido ----------------
    CPU_AVG_THRESHOLD = 70.0   # promedio
    MIN_SAMPLES = 3            # cuántos snapshots para considerar “sostenido”
    EXPIRE_MINUTES = 10
    BASE_PRIORITY_CLOSE = 90

    if samples >= MIN_SAMPLES and cpu_avg >= CPU_AVG_THRESHOLD and top_procs:
        top = top_procs[0]
        exe = (top.get("name") or "").strip()
        if exe:
            snooze_key = f"close_app:{exe.lower()}"
            if not is_snoozed(snooze_key, now.isoformat(timespec="seconds")):
                decision = gk.check("close_app", "R1", exe=exe)
                if decision != "deny":
                    spec = _build_action_spec(
                        action_type="close_app",
                        exe=exe,
                        risk_level="R1",
                        reason_signals=[
                            f"CPU alta sostenida (promedio ~{cpu_avg:.1f}% en {samples} muestras).",
                            f"CPU actual: {cpu_now:.1f}%.",
                            f"Proceso con más consumo: {exe} (cpu≈{top.get('cpu', 0):.1f}%, mem≈{top.get('mem', 0):.1f}%).",
                            "Acción limitada a apps permitidas y requiere confirmación.",
                        ],
                    )

                    # ✅ Aquí va el score ML (correctamente colocado)
                    ml_score = _safe_score("close_app", exe)
                    priority = _priority_from_score(BASE_PRIORITY_CLOSE, ml_score)

                    # (Opcional) añade el score a la spec para verlo en debug/UI
                    spec["ml_score"] = ml_score
                    spec["base_priority"] = BASE_PRIORITY_CLOSE
                    spec["final_priority"] = priority

                    recs.append(
                        Recommendation(
                            rec_id=str(uuid.uuid4()),
                            priority=priority,
                            category="performance",
                            spec=spec,
                            consent_text=consent_message(spec),
                            expires_at=(now + timedelta(minutes=EXPIRE_MINUTES)).isoformat(timespec="seconds"),
                        )
                    )

    # ---------------- Regla 2: RAM sostenida alta -> recomendación informativa (R0) ----------------
    RAM_AVG_THRESHOLD = 85.0
    BASE_PRIORITY_INFO = 50

    if samples >= MIN_SAMPLES and ram_avg >= RAM_AVG_THRESHOLD and top_procs:
        top = top_procs[0]
        exe = (top.get("name") or "").strip()
        if exe:
            snooze_key = f"hint_ram:{exe.lower()}"
            if not is_snoozed(snooze_key, now.isoformat(timespec="seconds")):
                spec = {
                    "risk_level": "R0",
                    "action_type": "info",
                    "change_summary": "La RAM está alta de forma sostenida; puedo ayudarte a identificar qué está consumiendo más.",
                    "method_steps": ["Solo lectura. No ejecutaré ninguna acción sin tu confirmación."],
                    "reason_signals": [
                        f"RAM alta sostenida (promedio ~{ram_avg:.1f}% en {samples} muestras).",
                        f"RAM actual: {ram_now:.1f}%.",
                        f"Proceso destacado: {exe} (cpu≈{top.get('cpu', 0):.1f}%, mem≈{top.get('mem', 0):.1f}%).",
                    ],
                    "rollback": None,
                    "data_not_access": ["No tocaré archivos, registro ni configuración del sistema."],
                    "targets": {"exe": exe},
                }

                # ✅ También podemos puntuar info si quieres (opcional). Si no hay datos: neutral.
                ml_score = _safe_score("info", exe)  # probablemente None => 0.5
                priority = _priority_from_score(BASE_PRIORITY_INFO, ml_score)

                spec["ml_score"] = ml_score
                spec["base_priority"] = BASE_PRIORITY_INFO
                spec["final_priority"] = priority

                recs.append(
                    Recommendation(
                        rec_id=str(uuid.uuid4()),
                        priority=priority,
                        category="health",
                        spec=spec,
                        consent_text=consent_message(spec),
                        expires_at=(now + timedelta(minutes=EXPIRE_MINUTES)).isoformat(timespec="seconds"),
                    )
                )

    recs.sort(key=lambda r: r.priority, reverse=True)
    return recs