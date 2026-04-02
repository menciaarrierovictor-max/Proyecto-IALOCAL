from __future__ import annotations

from pathlib import Path

import torch

from apps.ml.intent_model import IntentClassifier, encode_text


MODEL_PATH = Path("models/intent_classifier.pt")
ARTIFACTS_PATH = Path("models/intent_classifier_meta.pt")


class IntentMLPredictor:
    def __init__(self) -> None:
        self.model = None
        self.vocab = None
        self.max_len = None
        self.labels = None
        self.loaded = False
        self._try_load()

    def _try_load(self) -> None:
        if not MODEL_PATH.exists() or not ARTIFACTS_PATH.exists():
            self.loaded = False
            return

        meta = torch.load(ARTIFACTS_PATH, map_location="cpu")
        self.vocab = meta["vocab"]
        self.max_len = meta["max_len"]
        self.labels = meta["labels"]

        self.model = IntentClassifier(
            vocab_size=len(self.vocab),
            embed_dim=48,
            hidden_dim=64,
            num_classes=len(self.labels),
            pad_idx=0,
        )
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        self.model.eval()
        self.loaded = True

    def predict(self, text: str) -> dict:
        if not self.loaded:
            return {
                "loaded": False,
                "intent": "unknown",
                "confidence": 0.0,
                "scores": {},
            }

        encoded = encode_text(text, self.vocab, self.max_len)
        x = torch.tensor([encoded], dtype=torch.long)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]

        confidence, pred_idx = torch.max(probs, dim=0)
        pred_idx = pred_idx.item()
        confidence = float(confidence.item())

        scores = {
            self.labels[i]: float(probs[i].item())
            for i in range(len(self.labels))
        }

        return {
            "loaded": True,
            "intent": self.labels[pred_idx],
            "confidence": confidence,
            "scores": scores,
        }