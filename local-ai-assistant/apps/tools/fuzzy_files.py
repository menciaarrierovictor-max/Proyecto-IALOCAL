from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def find_similar_txt_files(folder: Path, requested_name: str, limit: int = 5) -> list[dict]:
    if not folder.exists() or not folder.is_dir():
        return []

    requested_name = requested_name.strip()
    requested_stem = Path(requested_name).stem.lower()
    requested_full = requested_name.lower()

    candidates = []

    for item in folder.iterdir():
        if not item.is_file():
            continue
        if item.suffix.lower() != ".txt":
            continue

        file_name = item.name
        file_stem = item.stem

        score_full = similarity(requested_full, file_name.lower())
        score_stem = similarity(requested_stem, file_stem.lower())
        score_contains = 1.0 if requested_stem and requested_stem in file_stem.lower() else 0.0

        score = max(score_full, score_stem, score_contains * 0.95)

        candidates.append(
            {
                "name": file_name,
                "path": str(item),
                "score": round(score, 4),
            }
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:limit]