from fastapi import APIRouter
from pathlib import Path
from datetime import datetime, timedelta
import json

import numpy as np
import torch
import torch.nn as nn

from apps.core.snapshot_store import load_snapshots, insert_anomaly, latest_anomalies
from apps.ml.model_autoencoder import AutoEncoder
from apps.core.consent import consent_message
from apps.core.gatekeeper import Gatekeeper

router = APIRouter()
gk = Gatekeeper()

MODEL_DIR = Path("apps/ml/models")
WEIGHTS = MODEL_DIR / "ae_anomaly.pt"
NORM = MODEL_DIR / "ae_norm.json"
THR = MODEL_DIR / "ae_threshold.json"


def row_to_vec(r):
    cpu = float(r["cpu"])
    ram = float(r["ram"])
    top_cpu = float(r["top_cpu"] or 0.0)
    top_mem = float(r["top_mem"] or 0.0)
    battery = float(r["battery"] or 0.0)
    on_ac = float(r["on_ac"] or 0.0)
    return [cpu, ram, top_cpu, top_mem, battery, on_ac]


@router.get("/latest")
def latest(limit: int = 20):
    return {"items": latest_anomalies(limit=limit)}


@router.post("/check")
def check(use: str = "p99", write: bool = True):
    """
    Ejecuta 1 chequeo con el AutoEncoder.
    - use: 'p95' o 'p99' (umbral de ae_threshold.json)
    - write: si True y hay anomalía, inserta en anomaly_events
    """
    if not WEIGHTS.exists() or not NORM.exists() or not THR.exists():
        return {
            "status": "error",
            "error": "Missing AE files (ae_anomaly.pt / ae_norm.json / ae_threshold.json)",
        }

    thr = json.loads(THR.read_text(encoding="utf-8"))
    if use not in thr:
        return {"status": "error", "error": f"Invalid 'use'={use}. Available: {list(thr.keys())}"}
    threshold = float(thr[use])

    norm = json.loads(NORM.read_text(encoding="utf-8"))
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)

    rows = load_snapshots(limit=1)
    if not rows:
        return {"status": "error", "error": "No snapshots found in system_snapshots."}

    r = rows[0]
    x = np.array(row_to_vec(r), dtype=np.float32)
    xn = (x - mean) / std

    model = AutoEncoder(in_dim=xn.shape[0], hidden=16, bottleneck=4)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        xb = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)  # [1, D]
        recon = model(xb)
        mse = float(nn.functional.mse_loss(recon, xb).item())

    is_anomaly = mse > threshold

    written = False
    if is_anomaly and write:
        insert_anomaly(
            score=mse,
            threshold=threshold,
            cpu=float(r["cpu"]),
            ram=float(r["ram"]),
            top_exe=r.get("top_exe"),
            note=f"AE anomaly: mse>{use}",
        )
        written = True

    return {
        "status": "ok",
        "mse": mse,
        "threshold": threshold,
        "use": use,
        "is_anomaly": is_anomaly,
        "written": written,
        "snapshot": {
            "cpu": float(r["cpu"]),
            "ram": float(r["ram"]),
            "top_exe": r.get("top_exe"),
        },
    }


@router.post("/check-and-recommend")
def check_and_recommend(use: str = "p99", write: bool = True):
    """
    Ejecuta /check y si hay anomalía devuelve una recomendación segura (close_app)
    SOLO si el top_exe está permitido por policy (Gatekeeper).
    """
    res = check(use=use, write=write)
    if res.get("status") != "ok":
        return res

    if not res.get("is_anomaly", False):
        return {"status": "ok", "is_anomaly": False, "recommendation": None, "check": res}

    top_exe = (res.get("snapshot") or {}).get("top_exe")
    if not top_exe or top_exe.lower() == "system idle process":
        return {
            "status": "ok",
            "is_anomaly": True,
            "recommendation": None,
            "check": res,
            "note": "Top exe no accionable",
        }

    decision = gk.check("close_app", "R1", exe=top_exe)
    if decision == "deny":
        return {
            "status": "ok",
            "is_anomaly": True,
            "recommendation": None,
            "check": res,
            "note": "Top exe no permitido por policy",
        }

    spec = {
        "risk_level": "R1",
        "action_type": "close_app",
        "change_summary": f"Voy a cerrar {top_exe}.",
        "method_steps": [
            "Usaré PowerShell con una plantilla segura para close_app.",
            f"Solo operaré sobre el ejecutable permitido: {top_exe}.",
            "No forzaré cierres ni haré cambios permanentes sin otra confirmación.",
        ],
        "reason_signals": [
            "He detectado una anomalía en el comportamiento del sistema.",
            f"MSE={res.get('mse'):.4f} > threshold({use})={res.get('threshold'):.4f}.",
            f"Top proceso actual: {top_exe}.",
        ],
        "rollback": "Puedo volver a abrir la app si la cierras.",
        "data_not_access": [
            "No tocaré carpetas del sistema",
            "No tocaré registro/servicios/drivers",
            "No leeré contenido personal",
        ],
        "targets": {"exe": top_exe, "path": None},
    }

    rec = {
        "rec_id": f"anomaly-{datetime.utcnow().isoformat(timespec='seconds')}",
        "priority": 100,
        "category": "anomaly",
        "expires_at": (datetime.utcnow() + timedelta(minutes=10)).isoformat(timespec="seconds"),
        "spec": spec,
        "consent_text": consent_message(spec),
    }

    return {"status": "ok", "is_anomaly": True, "check": res, "recommendation": rec}