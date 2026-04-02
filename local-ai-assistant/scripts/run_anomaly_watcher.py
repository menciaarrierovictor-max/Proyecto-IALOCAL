import time
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from apps.core.snapshot_store import load_snapshots, insert_anomaly
from apps.ml.model_autoencoder import AutoEncoder

MODEL_DIR = Path("apps/ml/models")
WEIGHTS = MODEL_DIR / "ae_anomaly.pt"
NORM = MODEL_DIR / "ae_norm.json"
THR = MODEL_DIR / "ae_threshold.json"

INTERVAL_SEC = 30
COOLDOWN_SEC = 300  # 5 min
_last_written_ts = 0.0

def row_to_vec(r):
    cpu = float(r["cpu"])
    ram = float(r["ram"])
    top_cpu = float(r["top_cpu"] or 0.0)
    top_mem = float(r["top_mem"] or 0.0)
    battery = float(r["battery"] or 0.0)
    on_ac = float(r["on_ac"] or 0.0)
    return [cpu, ram, top_cpu, top_mem, battery, on_ac]

def main(use: str = "p99"):
    global _last_written_ts

    thr = json.loads(THR.read_text(encoding="utf-8"))
    threshold = float(thr[use])

    norm = json.loads(NORM.read_text(encoding="utf-8"))
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)

    model = AutoEncoder(in_dim=6, hidden=16, bottleneck=4)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    print(f"👁️ watcher activo cada {INTERVAL_SEC}s | threshold({use})={threshold:.6f}")

    while True:
        rows = load_snapshots(limit=1)
        if not rows:
            time.sleep(INTERVAL_SEC)
            continue

        r = rows[0]
        x = np.array(row_to_vec(r), dtype=np.float32)
        xn = (x - mean) / std

        with torch.no_grad():
            xb = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)
            recon = model(xb)
            mse = float(nn.functional.mse_loss(recon, xb).item())

        is_anomaly = mse > threshold
        print(f"mse={mse:.6f} cpu={float(r['cpu']):.1f} ram={float(r['ram']):.1f} top={r.get('top_exe')} anomaly={is_anomaly}")

        now_ts = time.time()
        if is_anomaly and (now_ts - _last_written_ts) > COOLDOWN_SEC:
            insert_anomaly(
                score=mse,
                threshold=threshold,
                cpu=float(r["cpu"]),
                ram=float(r["ram"]),
                top_exe=r.get("top_exe"),
                note=f"AE anomaly (watcher): mse>{use}",
            )
            _last_written_ts = now_ts
            print("🚨 Anomalía registrada (cooldown 5 min)")

        time.sleep(INTERVAL_SEC)

if __name__ == "__main__":
    main()