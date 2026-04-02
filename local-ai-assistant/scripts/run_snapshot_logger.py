import time
from apps.core.tools.system_tools import system_snapshot
from apps.core.snapshot_store import insert_snapshot

INTERVAL_SEC = 10

def main():
    print(f"📡 Snapshot logger activo cada {INTERVAL_SEC}s. Ctrl+C para parar.")
    while True:
        snap = system_snapshot(top_n=1)
        top = (snap.get("top_processes") or [])
        top0 = top[0] if top else {}

        insert_snapshot(
            cpu=snap["cpu_percent"],
            ram=snap["ram_percent"],
            battery=snap.get("battery_percent"),
            on_ac=snap.get("on_ac_power"),
            top_exe=(top0.get("name") or None),
            top_cpu=(top0.get("cpu") if top0 else None),
            top_mem=(top0.get("mem") if top0 else None),
        )

        time.sleep(INTERVAL_SEC)

if __name__ == "__main__":
    main()