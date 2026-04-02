import json
from pathlib import Path
from typing import Optional

import torch

from apps.ml.model_ranker import RankerMLP

MODEL_DIR = Path("apps/ml/models")
VOCAB_PATH = MODEL_DIR / "ranker_vocab.json"
WEIGHTS_PATH = MODEL_DIR / "ranker_mlp.pt"

class RankerScorer:
    def __init__(self):
        self.model = None
        self.action2id = {}
        self.exe2id = {}

    def load(self) -> bool:
        if not (VOCAB_PATH.exists() and WEIGHTS_PATH.exists()):
            return False

        vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        self.action2id = vocab["action2id"]
        self.exe2id = vocab["exe2id"]

        in_dim = len(self.action2id) + len(self.exe2id)
        self.model = RankerMLP(in_dim=in_dim, hidden=64)
        self.model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
        self.model.eval()
        return True

    def score(self, action_type: str, exe: str) -> Optional[float]:
        if self.model is None:
            ok = self.load()
            if not ok:
                return None

        a = action_type.strip()
        e = exe.strip().lower()

        if a not in self.action2id or e not in self.exe2id:
            return None

        x = torch.zeros(len(self.action2id) + len(self.exe2id), dtype=torch.float32)
        x[self.action2id[a]] = 1.0
        x[len(self.action2id) + self.exe2id[e]] = 1.0

        with torch.no_grad():
            logit = self.model(x.unsqueeze(0)).squeeze(0)
            prob = torch.sigmoid(logit).item()
        return float(prob)

# scorer singleton (MVP)
scorer = RankerScorer()