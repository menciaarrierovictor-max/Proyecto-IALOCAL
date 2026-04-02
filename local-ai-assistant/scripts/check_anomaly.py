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

def row_to_vec(r):
    cpu = float(r["cpu"])
    ram = float(r["ram"])
    top_cpu = float(r["top_cpu"] or 0.0)
    top_mem = float(r["top_mem"] or 0.0)
    battery = float(r["battery"] or 0.0)
    on_ac = float(r["on_ac"] or 0.0)
    return [cpu, ram, top_cpu, top_mem, battery, on_ac]

def main(use: str = "p99"):
    if not WEIGHTS.exists() or not NORM.exists() or not THR.exists():
        raise FileNotFoundError("Faltan archivos del AE. Necesitas: ae_anomaly.pt, ae_norm.json, ae_threshold.json")

    thr = json.loads(THR.read_text(encoding="utf-8"))
    threshold = float(thr[use])

    norm = json.loads(NORM.read_text(encoding="utf-8"))
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)

    rows = load_snapshots(limit=1)
    if not rows:
        print("❌ No hay snapshots.")
        return

    r = rows[0]
    x = np.array(row_to_vec(r), dtype=np.float32)
    xn = (x - mean) / std

    model = AutoEncoder(in_dim=xn.shape[0], hidden=16, bottleneck=4)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    loss_fn = nn.MSELoss(reduction="mean")

    with torch.no_grad():
        xb = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)  # [1, D]
        recon = model(xb)
        mse = float(loss_fn(recon, xb).item())

    cpu = float(r["cpu"])
    ram = float(r["ram"])
    top_exe = r.get("top_exe")

    print(f"AE_MSE={mse:.6f} threshold({use})={threshold:.6f} cpu={cpu:.1f} ram={ram:.1f} top={top_exe}")

    if mse > threshold:
        insert_anomaly(
            score=mse,
            threshold=threshold,
            cpu=cpu,
            ram=ram,
            top_exe=top_exe,
            note=f"AE anomaly: mse>{use}",
        )
        print("🚨 Anomalía registrada en anomaly_events")
    else:
        print("✅ Normal (no se registra)")

if __name__ == "__main__":
    main()