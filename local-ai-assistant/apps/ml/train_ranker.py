import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from apps.ml.feature_store import load_feedback, build_vocab, make_examples
from apps.ml.model_ranker import RankerMLP

OUT_DIR = Path("apps/ml/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def train(epochs: int = 20, batch_size: int = 64, lr: float = 1e-3):
    rows = load_feedback(limit=20000)
    if len(rows) < 50:
        print("❌ Muy pocos datos en recommendation_feedback. Necesitas más feedback para entrenar.")
        return

    action2id, exe2id = build_vocab(rows)
    X, y = make_examples(rows, action2id, exe2id)

    if len(X) < 30:
        print("❌ Tras filtrar outcomes, quedan pocos ejemplos. Ejecuta más recomendaciones y guarda feedback.")
        return

    # train/val split
    idx = list(range(len(X)))
    random.shuffle(idx)
    split = int(0.8 * len(idx))
    tr_idx, va_idx = idx[:split], idx[split:]

    X_t = torch.tensor([X[i] for i in tr_idx], dtype=torch.float32)
    y_t = torch.tensor([y[i] for i in tr_idx], dtype=torch.float32)
    X_v = torch.tensor([X[i] for i in va_idx], dtype=torch.float32)
    y_v = torch.tensor([y[i] for i in va_idx], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_v, y_v), batch_size=batch_size, shuffle=False)

    model = RankerMLP(in_dim=X_t.shape[1], hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = 1e9
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * xb.size(0)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        va_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = loss_fn(logits, yb)
                va_loss += float(loss.item()) * xb.size(0)

                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                correct += int((preds == yb).sum().item())
                total += yb.numel()

        va_loss /= max(1, len(val_loader.dataset))
        acc = correct / max(1, total)

        print(f"Epoch {ep:02d} | train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_acc={acc:.3f}")

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), OUT_DIR / "ranker_mlp.pt")
            (OUT_DIR / "ranker_vocab.json").write_text(
                json.dumps({"action2id": action2id, "exe2id": exe2id}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    print("✅ Modelo guardado en apps/ml/models/ranker_mlp.pt")
    print("✅ Vocab guardado en apps/ml/models/ranker_vocab.json")

if __name__ == "__main__":
    train()