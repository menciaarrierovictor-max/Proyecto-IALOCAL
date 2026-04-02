from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional

from send2trash import send2trash


FILE_TYPE_FOLDERS = {
    ".pdf": "PDF",
    ".doc": "Documentos",
    ".docx": "Documentos",
    ".jpg": "Imagenes",
    ".jpeg": "Imagenes",
    ".png": "Imagenes",
    ".gif": "Imagenes",
    ".bmp": "Imagenes",
    ".webp": "Imagenes",
    ".zip": "Comprimidos",
    ".rar": "Comprimidos",
    ".7z": "Comprimidos",
    ".csv": "Datos",
    ".xlsx": "Datos",
    ".xls": "Datos",
    ".pptx": "Presentaciones",
    ".mp3": "Audio",
    ".wav": "Audio",
    ".mp4": "Video",
    ".mkv": "Video",
}

BASE_NEVER_TOUCH_EXTENSIONS = {
    ".sys",
    ".dll",
    ".drv",
    ".ini",
    ".winmd",
    ".msix",
}


def build_never_touch_extensions(preferences: Optional[dict] = None) -> set[str]:
    preferences = preferences or {}
    blocked = set(BASE_NEVER_TOUCH_EXTENSIONS)

    if preferences.get("touch_shortcuts", False) is False:
        blocked.update({".lnk", ".url"})

    if preferences.get("move_installers", False) is False:
        blocked.update({".exe", ".msi"})

    if preferences.get("move_text_files", False) is False:
        blocked.update({".txt", ".json"})

    blocked.update(set(preferences.get("block_extensions", [])))
    return blocked


def is_protected_by_name(file_path: Path, preferences: Optional[dict] = None) -> bool:
    preferences = preferences or {}
    markers = preferences.get("protected_name_markers", [])
    name = file_path.name
    return any(marker in name for marker in markers)


def list_files(target_path: str) -> List[Path]:
    base = Path(target_path)
    if not base.exists():
        raise FileNotFoundError(f"La ruta no existe: {target_path}")
    if not base.is_dir():
        raise NotADirectoryError(f"La ruta no es una carpeta: {target_path}")

    return [p for p in base.iterdir() if p.is_file()]


def analyze_folder(target_path: str, preferences: Optional[dict] = None) -> Dict[str, int]:
    files = list_files(target_path)
    summary: Dict[str, int] = {}
    never_touch = build_never_touch_extensions(preferences)

    for f in files:
        ext = f.suffix.lower()

        if is_protected_by_name(f, preferences):
            summary["Ignorados"] = summary.get("Ignorados", 0) + 1
            continue

        if ext in never_touch:
            summary["Ignorados"] = summary.get("Ignorados", 0) + 1
            continue

        folder_name = FILE_TYPE_FOLDERS.get(ext, "Otros")
        summary[folder_name] = summary.get(folder_name, 0) + 1

    return summary


def organize_folder_by_type(
    target_path: str,
    dry_run: bool = True,
    preferences: Optional[dict] = None
) -> Dict[str, object]:
    base = Path(target_path)
    files = list_files(target_path)
    never_touch = build_never_touch_extensions(preferences)

    moved_files = []
    skipped_files = []

    for f in files:
        ext = f.suffix.lower()

        if is_protected_by_name(f, preferences):
            skipped_files.append(
                {
                    "file": str(f),
                    "reason": "Nombre protegido por preferencia del usuario",
                }
            )
            continue

        if ext in never_touch:
            skipped_files.append(
                {
                    "file": str(f),
                    "reason": f"Extensión sensible ignorada: {ext}",
                }
            )
            continue

        folder_name = FILE_TYPE_FOLDERS.get(ext)

        if folder_name is None:
            skipped_files.append(
                {
                    "file": str(f),
                    "reason": f"Extensión no clasificada: {ext or '[sin extensión]'}",
                }
            )
            continue

        destination_dir = base / folder_name
        destination_file = destination_dir / f.name

        if dry_run:
            moved_files.append(
                {
                    "from": str(f),
                    "to": str(destination_file),
                    "folder": folder_name,
                }
            )
            continue

        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(destination_file))
        moved_files.append(
            {
                "from": str(f),
                "to": str(destination_file),
                "folder": folder_name,
            }
        )

    return {
        "target_path": str(base),
        "dry_run": dry_run,
        "moved_count": len(moved_files),
        "skipped_count": len(skipped_files),
        "planned_or_done_moves": moved_files,
        "skipped": skipped_files,
    }


def make_directory(target_path: str, dry_run: bool = True) -> Dict[str, object]:
    path = Path(target_path)

    if dry_run:
        return {
            "dry_run": True,
            "action": "make_dir",
            "target_path": str(path),
            "would_create": not path.exists(),
        }

    path.mkdir(parents=True, exist_ok=True)
    return {
        "dry_run": False,
        "action": "make_dir",
        "target_path": str(path),
        "created": path.exists(),
    }


def create_text_file(target_path: str, content: str = "", dry_run: bool = True) -> Dict[str, object]:
    path = Path(target_path)

    if dry_run:
        return {
            "dry_run": True,
            "action": "create_file",
            "target_path": str(path),
            "would_create": not path.exists(),
            "content_preview": content[:100],
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {
        "dry_run": False,
        "action": "create_file",
        "target_path": str(path),
        "created": path.exists(),
    }


def list_directory(target_path: str) -> Dict[str, object]:
    base = Path(target_path)
    if not base.exists():
        raise FileNotFoundError(f"La ruta no existe: {target_path}")
    if not base.is_dir():
        raise NotADirectoryError(f"La ruta no es una carpeta: {target_path}")

    files = []
    folders = []

    for item in base.iterdir():
        if item.is_dir():
            folders.append(item.name)
        else:
            files.append(item.name)

    return {
        "target_path": str(base),
        "folders": sorted(folders),
        "files": sorted(files),
        "folder_count": len(folders),
        "file_count": len(files),
    }


def read_text_file(target_path: str, max_chars: int = 1500) -> Dict[str, object]:
    path = Path(target_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {target_path}")
    if not path.is_file():
        raise FileNotFoundError(f"La ruta no es un archivo válido: {target_path}")
    if path.suffix.lower() != ".txt":
        raise ValueError("Solo se permite leer archivos .txt en esta acción")

    content = path.read_text(encoding="utf-8", errors="replace")
    preview = content[:max_chars]

    return {
        "target_path": str(path),
        "content_preview": preview,
        "truncated": len(content) > max_chars,
    }


def move_file_to(target_path: str, destination_path: str, dry_run: bool = True) -> Dict[str, object]:
    src = Path(target_path)
    dst = Path(destination_path)

    if not src.exists():
        raise FileNotFoundError(f"No existe el archivo origen: {target_path}")
    if not src.is_file():
        raise FileNotFoundError(f"La ruta origen no es un archivo: {target_path}")

    if dry_run:
        return {
            "dry_run": True,
            "action": "move_file",
            "from": str(src),
            "to": str(dst),
        }

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return {
        "dry_run": False,
        "action": "move_file",
        "from": str(src),
        "to": str(dst),
        "moved": dst.exists(),
    }


def rename_file_to(target_path: str, new_name: str, dry_run: bool = True) -> Dict[str, object]:
    src = Path(target_path)
    if not src.exists():
        raise FileNotFoundError(f"No existe el archivo: {target_path}")
    if not src.is_file():
        raise FileNotFoundError(f"La ruta no es un archivo: {target_path}")

    dst = src.with_name(new_name)

    if dry_run:
        return {
            "dry_run": True,
            "action": "rename_file",
            "from": str(src),
            "to": str(dst),
        }

    src.rename(dst)
    return {
        "dry_run": False,
        "action": "rename_file",
        "from": str(src),
        "to": str(dst),
        "renamed": dst.exists(),
    }


def delete_file(target_path: str, dry_run: bool = True) -> Dict[str, object]:
    path = Path(target_path)

    if not path.exists():
        raise FileNotFoundError(f"No existe la ruta: {target_path}")

    is_file = path.is_file()
    is_dir = path.is_dir()

    item_count = 1
    if is_dir:
        try:
            item_count = sum(1 for _ in path.iterdir())
        except Exception:
            item_count = 0

    if dry_run:
        return {
            "dry_run": True,
            "action": "delete_file",
            "target_path": str(path),
            "file_name": path.name,
            "exists": True,
            "is_file": is_file,
            "is_dir": is_dir,
            "item_count": item_count,
            "mode": "trash",
            "would_send_to_trash": True,
        }

    send2trash(str(path))

    return {
        "dry_run": False,
        "action": "delete_file",
        "target_path": str(path),
        "file_name": path.name,
        "exists": path.exists(),
        "is_file": is_file,
        "is_dir": is_dir,
        "item_count": item_count,
        "mode": "trash",
        "sent_to_trash": not path.exists(),
    }


def group_txt_into_folder(
    target_path: str,
    destination_folder_name: str,
    dry_run: bool = True,
) -> Dict[str, object]:
    base = Path(target_path)
    if not base.exists():
        raise FileNotFoundError(f"La ruta no existe: {target_path}")
    if not base.is_dir():
        raise NotADirectoryError(f"La ruta no es una carpeta: {target_path}")

    destination_dir = base / destination_folder_name
    moved_files = []
    skipped_files = []

    txt_files = []
    for item in sorted(base.iterdir(), key=lambda p: p.name.lower()):
        if item.is_file() and item.suffix.lower() == ".txt":
            txt_files.append(item)

    for txt_file in txt_files:
        destination_file = destination_dir / txt_file.name

        if dry_run:
            moved_files.append(
                {
                    "from": str(txt_file),
                    "to": str(destination_file),
                    "folder": destination_folder_name,
                }
            )
            continue

        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(txt_file), str(destination_file))
        moved_files.append(
            {
                "from": str(txt_file),
                "to": str(destination_file),
                "folder": destination_folder_name,
            }
        )

    return {
        "target_path": str(base),
        "dry_run": dry_run,
        "action": "group_txt_into_folder",
        "destination_folder": str(destination_dir),
        "destination_folder_name": destination_folder_name,
        "moved_count": len(moved_files),
        "skipped_count": len(skipped_files),
        "planned_or_done_moves": moved_files,
        "skipped": skipped_files,
    }


def group_folders_into_folder(
    target_path: str,
    destination_folder_name: str,
    dry_run: bool = True,
) -> Dict[str, object]:
    base = Path(target_path)
    if not base.exists():
        raise FileNotFoundError(f"La ruta no existe: {target_path}")
    if not base.is_dir():
        raise NotADirectoryError(f"La ruta no es una carpeta: {target_path}")

    destination_dir = base / destination_folder_name
    moved_folders = []
    skipped_folders = []

    folders_to_move = []
    for item in sorted(base.iterdir(), key=lambda p: p.name.lower()):
        if item.is_dir() and item.name != destination_folder_name:
            folders_to_move.append(item)

    for folder in folders_to_move:
        destination_folder = destination_dir / folder.name

        if dry_run:
            moved_folders.append(
                {
                    "from": str(folder),
                    "to": str(destination_folder),
                    "folder": destination_folder_name,
                }
            )
            continue

        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(destination_folder))
        moved_folders.append(
            {
                "from": str(folder),
                "to": str(destination_folder),
                "folder": destination_folder_name,
            }
        )

    return {
        "target_path": str(base),
        "dry_run": dry_run,
        "action": "group_folders_into_folder",
        "destination_folder": str(destination_dir),
        "destination_folder_name": destination_folder_name,
        "moved_count": len(moved_folders),
        "skipped_count": len(skipped_folders),
        "planned_or_done_moves": moved_folders,
        "skipped": skipped_folders,
    }