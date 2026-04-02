from fastapi import APIRouter
import psutil

router = APIRouter()

@router.get("/snapshot")
def snapshot():
    cpu = psutil.cpu_percent(interval=0.2)
    ram = psutil.virtual_memory().percent

    bat = psutil.sensors_battery()
    battery_percent = float(bat.percent) if bat else None
    on_ac_power = bool(bat.power_plugged) if bat else None

    return {
        "cpu_percent": float(cpu),
        "ram_percent": float(ram),
        "battery_percent": battery_percent,
        "on_ac_power": on_ac_power
    }