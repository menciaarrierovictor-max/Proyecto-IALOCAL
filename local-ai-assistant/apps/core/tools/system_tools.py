import psutil
from typing import Dict, Any, List, Optional


def system_snapshot(top_n: int = 5) -> Dict[str, Any]:
    """
    Snapshot seguro (R0): solo métricas agregadas y top procesos por nombre.
    """
    cpu = float(psutil.cpu_percent(interval=0.2))
    ram = float(psutil.virtual_memory().percent)

    bat = psutil.sensors_battery()
    battery_percent: Optional[float] = float(bat.percent) if bat else None
    on_ac_power: Optional[bool] = bool(bat.power_plugged) if bat else None

    procs: List[Dict[str, Any]] = []
    for p in psutil.process_iter(["name", "cpu_percent", "memory_percent"]):
        try:
            procs.append(
                {
                    "name": p.info.get("name"),
                    "cpu": float(p.info.get("cpu_percent") or 0.0),
                    "mem": float(p.info.get("memory_percent") or 0.0),
                }
            )
        except Exception:
            continue

    procs.sort(key=lambda x: (x["cpu"], x["mem"]), reverse=True)

    return {
        "cpu_percent": cpu,
        "ram_percent": ram,
        "battery_percent": battery_percent,
        "on_ac_power": on_ac_power,
        "top_processes": procs[:top_n],
    }