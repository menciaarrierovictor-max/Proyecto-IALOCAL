from __future__ import annotations

from typing import Optional

from apps.agent.memory import MemoryStore


class PreferenceUpdater:
    def __init__(self) -> None:
        self.memory = MemoryStore()

    def update_from_text(self, user_text: str) -> str:
        text = user_text.lower()

        # Desktop / PDFs
        if "no muevas pdf" in text and "escritorio" in text:
            rules = self.memory.get_scope_rules("desktop")
            rules["block_extensions"] = list(set(rules.get("block_extensions", []) + [".pdf"]))
            self.memory.set_scope_rules("desktop", rules)
            return "He guardado la preferencia: no mover PDFs en el Escritorio."

        if "sí mueve pdf" in text and "escritorio" in text:
            rules = self.memory.get_scope_rules("desktop")
            current = set(rules.get("block_extensions", []))
            current.discard(".pdf")
            rules["block_extensions"] = list(current)
            self.memory.set_scope_rules("desktop", rules)
            return "He guardado la preferencia: sí puedo mover PDFs en el Escritorio."

        # Downloads / installers
        if "descargas" in text and "mover instaladores" in text:
            rules = self.memory.get_scope_rules("downloads")
            rules["move_installers"] = True
            self.memory.set_scope_rules("downloads", rules)
            return "He guardado la preferencia: en Descargas sí puedo mover instaladores."

        if "descargas" in text and ("no mover instaladores" in text or "no muevas instaladores" in text):
            rules = self.memory.get_scope_rules("downloads")
            rules["move_installers"] = False
            self.memory.set_scope_rules("downloads", rules)
            return "He guardado la preferencia: en Descargas no moveré instaladores."

        # Protected markers
        if "[fijo]" in text and ("no toques" in text or "ignora" in text):
            prefs = self.memory.get_preferences()
            markers = set(prefs.get("protected_name_markers", []))
            markers.add("[FIJO]")
            self.memory.update_preference("protected_name_markers", list(markers))
            return "He guardado la preferencia: no tocar archivos marcados con [FIJO]."

        if "_importante" in text and ("no toques" in text or "ignora" in text):
            prefs = self.memory.get_preferences()
            markers = set(prefs.get("protected_name_markers", []))
            markers.add("_IMPORTANTE")
            self.memory.update_preference("protected_name_markers", list(markers))
            return "He guardado la preferencia: no tocar archivos marcados con _IMPORTANTE."

        # Ignored folders
        if "ignora la carpeta importante" in text or "no toques la carpeta importante" in text:
            prefs = self.memory.get_preferences()
            folders = set(prefs.get("ignored_folder_names", []))
            folders.add("IMPORTANTE")
            self.memory.update_preference("ignored_folder_names", list(folders))
            return "He guardado la preferencia: ignorar la carpeta IMPORTANTE."

        return "No he detectado una preferencia soportada para guardar todavía."