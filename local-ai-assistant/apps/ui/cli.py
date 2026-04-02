import os
import sys
import json
import time
import requests
from typing import Any, Dict, List, Optional

BASE_URL = os.environ.get("ASSISTANT_API", "http://127.0.0.1:8000")

def _get(path: str, params: Optional[dict] = None) -> dict:
    r = requests.get(f"{BASE_URL}{path}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()

def _post(path: str, payload: dict, params: Optional[dict] = None) -> dict:
    r = requests.post(f"{BASE_URL}{path}", params=params, json=payload, timeout=20)
    r.raise_for_status()
    return r.json()

def _print_header(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def _short(s: str, n: int = 100) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 3] + "..."

def fetch_recommendations(use_demo: bool = False) -> List[Dict[str, Any]]:
    data = _get("/recommendations/demo") if use_demo else _get("/recommendations")
    return data.get("items", [])

def fetch_anomalies(limit: int = 10) -> List[Dict[str, Any]]:
    data = _get("/anomalies/latest", params={"limit": limit})
    return data.get("items", [])

def check_and_recommend(use: str = "p95", write: bool = True) -> Optional[Dict[str, Any]]:
    data = _post("/anomalies/check-and-recommend", payload={}, params={"use": use, "write": str(write).lower()})
    return data.get("recommendation")

def show_recommendations(items: List[Dict[str, Any]]):
    if not items:
        print("No hay recomendaciones ahora mismo.")
        return

    for i, r in enumerate(items, start=1):
        spec = r.get("spec", {})
        action = spec.get("action_type", "?")
        targets = spec.get("targets", {}) or {}
        exe = targets.get("exe") or ""
        prio = r.get("priority", "?")
        cat = r.get("category", "?")
        summary = spec.get("change_summary", "")
        ml = spec.get("ml_score", None)
        ml_txt = f" | ml={ml:.2f}" if isinstance(ml, (int, float)) else ""
        print(f"[{i}] prio={prio} cat={cat} action={action}{ml_txt}")
        print(f"    {summary}")
        if exe:
            print(f"    target: {_short(exe, 120)}")

def choose_index(max_n: int) -> Optional[int]:
    raw = input("\nSelecciona número (o Enter para cancelar): ").strip()
    if raw == "":
        return None
    if not raw.isdigit():
        print("Entrada inválida.")
        return None
    idx = int(raw)
    if idx < 1 or idx > max_n:
        print("Fuera de rango.")
        return None
    return idx - 1

def act_on_recommendation(rec: Dict[str, Any]):
    spec = rec.get("spec", {})
    action_type = spec.get("action_type")
    targets = spec.get("targets", {}) or {}
    exe = targets.get("exe")
    path = targets.get("path", None)

    if action_type == "info":
        _print_header("INFO")
        print(rec.get("consent_text") or spec.get("change_summary") or "")
        return

    if not action_type or not exe:
        print("Recomendación incompleta (falta action_type o exe).")
        return

    print("\nOpciones:")
    print("  1) Ejecutar una vez")
    print("  2) Permitir siempre (solo esta acción + esta app)")
    print("  3) Snooze (no molestar por X minutos)")
    print("  4) Rechazar")

    choice = input("Elige opción (1-4): ").strip()
    if choice not in ("1", "2", "3", "4"):
        print("Opción inválida.")
        return

    decision = "deny"
    outcome = "rejected"
    snooze_minutes = 30

    if choice == "1":
        decision = "allow_once"
        outcome = "executed"
    elif choice == "2":
        decision = "allow_always"
        outcome = "executed"
    elif choice == "3":
        decision = "deny"
        outcome = "snoozed"
        raw = input("Minutos de snooze (default 60): ").strip()
        snooze_minutes = int(raw) if raw.isdigit() else 60
    elif choice == "4":
        decision = "deny"
        outcome = "rejected"

    rec_id = rec.get("rec_id", f"cli-{int(time.time())}")

    payload = {
        "rec_id": rec_id,
        "action_type": action_type,
        "exe": exe,
        "risk_level": spec.get("risk_level", "R1"),
        "reason_signals": spec.get("reason_signals", ["CLI user action"]),
        "decision": decision,
        "path": path,
        "outcome": outcome,
        "note": "cli",
        "snooze_minutes": snooze_minutes,
    }

    res = _post("/recommendations/act", payload=payload)
    print("\nResultado:")
    print(json.dumps(res, indent=2, ensure_ascii=False))

def main():
    _print_header("Local AI Assistant - CLI")
    print(f"API: {BASE_URL}")

    while True:
        print("\nMenú:")
        print("  1) Ver recomendaciones (reales)")
        print("  2) Ver recomendaciones (demo)")
        print("  3) Ver anomalías recientes")
        print("  4) Check anomalía + recomendación (p95)")
        print("  5) Salir")

        opt = input("Elige (1-5): ").strip()
        if opt == "5":
            print("Bye.")
            return

        if opt == "1":
            _print_header("RECOMENDACIONES")
            items = fetch_recommendations(use_demo=False)
            show_recommendations(items)
            if items:
                idx = choose_index(len(items))
                if idx is not None:
                    _print_header("CONSENTIMIENTO")
                    print(items[idx].get("consent_text") or "")
                    act_on_recommendation(items[idx])

        elif opt == "2":
            _print_header("RECOMENDACIONES (DEMO)")
            items = fetch_recommendations(use_demo=True)
            show_recommendations(items)
            if items:
                idx = choose_index(len(items))
                if idx is not None:
                    _print_header("CONSENTIMIENTO")
                    print(items[idx].get("consent_text") or "")
                    act_on_recommendation(items[idx])

        elif opt == "3":
            _print_header("ANOMALÍAS RECIENTES")
            items = fetch_anomalies(limit=10)
            if not items:
                print("No hay anomalías registradas.")
            else:
                for a in items:
                    print(f"- {a.get('created_at')} score={a.get('score')} thr={a.get('threshold')} cpu={a.get('cpu')} ram={a.get('ram')} top={a.get('top_exe')} note={a.get('note')}")

        elif opt == "4":
            _print_header("CHECK ANOMALÍA + RECOMENDACIÓN")
            rec = check_and_recommend(use="p95", write=True)
            if not rec:
                print("No hay recomendación (o no hay anomalía / top no accionable).")
            else:
                print(rec.get("consent_text") or "")
                act_on_recommendation(rec)

        else:
            print("Opción inválida.")

if __name__ == "__main__":
    main()