from __future__ import annotations

from pathlib import Path
from typing import Optional


ALLOWED_BASE_PATHS = {
    "desktop": Path.home() / "Desktop",
    "downloads": Path.home() / "Downloads",
    "documents": Path.home() / "Documents",
}


def get_allowed_base_paths() -> dict[str, Path]:
    return ALLOWED_BASE_PATHS.copy()


def get_base_path(base_name: str) -> Optional[Path]:
    return ALLOWED_BASE_PATHS.get(base_name)


def resolve_safe_path(base_name: str, *parts: str) -> Optional[Path]:
    base = get_base_path(base_name)
    if not base:
        return None

    candidate = base
    for part in parts:
        if part:
            candidate = candidate / part

    if is_safe_path(candidate):
        return candidate

    return None


def is_safe_path(path: Path) -> bool:
    try:
        resolved = path.resolve(strict=False)

        for allowed_root in ALLOWED_BASE_PATHS.values():
            root_resolved = allowed_root.resolve(strict=False)
            try:
                resolved.relative_to(root_resolved)
                return True
            except ValueError:
                continue

        return False
    except Exception:
        return False


def explain_allowed_locations() -> list[str]:
    return ["Escritorio", "Documentos", "Descargas"]