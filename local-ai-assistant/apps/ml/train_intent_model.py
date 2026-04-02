from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from apps.ml.data import ID_TO_LABEL, LABEL_TO_ID, TRAIN_SAMPLES
from apps.ml.intent_model import (
    IntentClassifier,
    build_vocab,
    encode_text,
)


MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "intent_classifier.pt"
ARTIFACTS_PATH = MODEL_DIR / "intent_classifier_meta.pt"


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    texts = [text for text, _ in TRAIN_SAMPLES]
    labels = [LABEL_TO_ID[label] for _, label in TRAIN_SAMPLES]

    max_len = 12
    vocab = build_vocab(texts, min_freq=1)

    X = [encode_text(text, vocab, max_len=max_len) for text in texts]
    y = labels

    X_tensor = torch.tensor(X, dtype=torch.long)
    y_tensor = torch.tensor(y, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = IntentClassifier(
        vocab_size=len(vocab),
        embed_dim=48,
        hidden_dim=64,
        num_classes=len(LABEL_TO_ID),
        pad_idx=0,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()

    epochs = 60

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        acc = correct / total if total else 0.0
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} - loss={total_loss:.4f} - acc={acc:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    torch.save(
        {
            "vocab": vocab,
            "max_len": max_len,
            "labels": ID_TO_LABEL,
        },
        ARTIFACTS_PATH,
    )

    print(f"\nModelo guardado en: {MODEL_PATH}")
    print(f"Metadatos guardados en: {ARTIFACTS_PATH}")


if __name__ == "__main__":
    main()