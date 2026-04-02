import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from apps.core.snapshot_store import load_snapshots
from apps.ml.model_autoencoder import AutoEncoder

MODEL_DIR = Path("apps/ml/models")
WEIGHTS = MODEL_DIR / "ae_anomaly.pt"
NORM = MODEL_DIR / "ae_norm.json"
OUT = MODEL_DIR / "ae_threshold.json"

def row_to_vec(r):
    cpu = float(r["cpu"])
    ram = float(r["ram"])
    top_cpu = float(r["top_cpu"] or 0.0)
    top_mem = float(r["top_mem"] or 0.0)
    battery = float(r["battery"] or 0.0)
    on_ac = float(r["on_ac"] or 0.0)
    return [cpu, ram, top_cpu, top_mem, battery, on_ac]

def main(limit: int = 5000, p95: float = 95.0, p99: float = 99.0):
    if not WEIGHTS.exists() or not NORM.exists():
        raise FileNotFoundError("Faltan ae_anomaly.pt o ae_norm.json. Entrena primero el autoencoder.")

    norm = json.loads(NORM.read_text(encoding="utf-8"))
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)

    rows = load_snapshots(limit=limit)
    if len(rows) < 200:
        raise RuntimeError("Muy pocos snapshots para calcular threshold.")

    X = np.array([row_to_vec(r) for r in rows], dtype=np.float32)
    Xn = (X - mean) / std

    model = AutoEncoder(in_dim=Xn.shape[1], hidden=16, bottleneck=4)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    loss_fn = nn.MSELoss(reduction="none")

    errs = []
    with torch.no_grad():
        xb = torch.tensor(Xn, dtype=torch.float32)
        recon = model(xb)
        per_feat = loss_fn(recon, xb)         # [N, D]
        mse = per_feat.mean(dim=1).cpu().numpy()  # [N]
        errs = mse

    t95 = float(np.percentile(errs, p95))
    t99 = float(np.percentile(errs, p99))

    OUT.write_text(json.dumps({"p95": t95, "p99": t99, "n": int(len(errs))}, indent=2), encoding="utf-8")
    print(f"✅ Threshold guardado en {OUT}")
    print(f"p95={t95:.6f} | p99={t99:.6f} | n={len(errs)}")

if __name__ == "__main__":
    main()