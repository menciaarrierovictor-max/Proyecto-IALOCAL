import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from apps.core.snapshot_store import load_snapshots
from apps.ml.model_autoencoder import AutoEncoder

OUT_DIR = Path("apps/ml/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def row_to_vec(r):
    # 6 features simples (todas numéricas)
    cpu = float(r["cpu"])
    ram = float(r["ram"])
    top_cpu = float(r["top_cpu"] or 0.0)
    top_mem = float(r["top_mem"] or 0.0)
    battery = float(r["battery"] or 0.0)
    on_ac = float(r["on_ac"] or 0.0)
    return [cpu, ram, top_cpu, top_mem, battery, on_ac]

def train(epochs: int = 30, batch_size: int = 128, lr: float = 1e-3, limit: int = 5000):
    rows = load_snapshots(limit=limit)
    if len(rows) < 200:
        print("❌ Muy pocos snapshots. Deja el logger corriendo más rato.")
        return

    X = np.array([row_to_vec(r) for r in rows], dtype=np.float32)

    # Normalización (guardamos mean/std)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xn = (X - mean) / std

    # train/val split
    n = len(Xn)
    split = int(0.8 * n)
    Xtr, Xva = Xn[:split], Xn[split:]

    tr_loader = DataLoader(TensorDataset(torch.tensor(Xtr)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.tensor(Xva)), batch_size=batch_size, shuffle=False)

    model = AutoEncoder(in_dim=Xn.shape[1], hidden=16, bottleneck=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best = 1e9
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for (xb,) in tr_loader:
            opt.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * xb.size(0)
        tr_loss /= len(tr_loader.dataset)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for (xb,) in va_loader:
                recon = model(xb)
                loss = loss_fn(recon, xb)
                va_loss += float(loss.item()) * xb.size(0)
        va_loss /= max(1, len(va_loader.dataset))

        print(f"Epoch {ep:02d} | train_mse={tr_loss:.6f} val_mse={va_loss:.6f}")

        if va_loss < best:
            best = va_loss
            torch.save(model.state_dict(), OUT_DIR / "ae_anomaly.pt")
            (OUT_DIR / "ae_norm.json").write_text(
                json.dumps({"mean": mean.tolist(), "std": std.tolist()}, indent=2),
                encoding="utf-8",
            )

    print("✅ Autoencoder guardado en apps/ml/models/ae_anomaly.pt")
    print("✅ Normalización guardada en apps/ml/models/ae_norm.json")

if __name__ == "__main__":
    train()