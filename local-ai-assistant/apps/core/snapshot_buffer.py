from collections import deque
from typing import Deque, Dict, Any, List

class SnapshotBuffer:
    def __init__(self, maxlen: int = 6):
        self.buf: Deque[Dict[str, Any]] = deque(maxlen=maxlen)

    def add(self, snap: Dict[str, Any]) -> None:
        self.buf.append(snap)

    def items(self) -> List[Dict[str, Any]]:
        return list(self.buf)

    def mean(self, key: str) -> float:
        xs = [float(s.get(key, 0.0)) for s in self.buf if s.get(key) is not None]
        return sum(xs) / len(xs) if xs else 0.0

    def ready(self, n: int) -> bool:
        return len(self.buf) >= n