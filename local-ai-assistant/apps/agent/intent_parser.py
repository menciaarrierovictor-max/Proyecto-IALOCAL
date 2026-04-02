from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from apps.tools.safe_paths import get_allowed_base_paths

BASE_PATHS = get_allowed_base_paths()


@dataclass
class ParsedIntent:
    intent: str
    confidence: float
    target_base: Optional[str] = None
    target_path: Optional[str] = None
    folder_name: Optional[str] = None
    file_name: Optional[str] = None
    new_name: Optional[str] = None
    content: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)
    clarification: Optional[dict[str, Any]] = None


class IntentParser:
    EXACT_INTENTS: dict[str, tuple[set[str], float]] = {
        "conversation_close": (
            {
                "adios",
                "hasta luego",
                "mañana seguimos",
                "manana seguimos",
                "seguimos mañana",
                "seguimos manana",
                "luego seguimos",
                "lo dejamos por hoy",
                "por hoy suficiente",
                "ya seguimos luego",
                "mañana continuamos",
                "manana continuamos",
                "continuamos mañana",
                "continuamos manana",
                "lo dejamos aqui",
                "dejamos esto por hoy",
            },
            0.98,
        ),
        "gratitude": (
            {
                "gracias",
                "muchas gracias",
                "gracias chat",
                "te lo agradezco",
                "gracias por la ayuda",
                "mil gracias",
            },
            0.98,
        ),
        "short_positive_feedback": (
            {
                "genial",
                "perfecto",
                "vale genial",
                "todo correcto",
                "correcto",
                "muy bien",
                "buen trabajo",
                "estupendo",
                "fenomenal",
            },
            0.97,
        ),
        "greeting": (
            {
                "hola",
                "hola chat",
                "buenas",
                "buenas chat",
                "hey",
                "holi",
                "que tal",
                "como estas",
                "como vas",
                "buenos dias",
                "buenas tardes",
                "buenas noches",
            },
            0.98,
        ),
        "confirm_strong_yes": (
            {
                "confirmar",
                "confirmacion",
                "confirmo fuerte",
                "autorizo",
                "autorizar",
            },
            0.99,
        ),
        "confirm_yes": (
            {
                "si",
                "vale",
                "ok",
                "okay",
                "de acuerdo",
                "confirmo",
                "adelante",
                "hazlo",
                "hazlo ya",
                "claro",
                "por supuesto",
                "correcto",
                "perfecto",
            },
            0.98,
        ),
        "confirm_no": (
            {
                "no",
                "mejor no",
                "cancelar",
                "cancela",
                "para",
                "detenlo",
                "dejalo",
                "olvidalo",
            },
            0.98,
        ),
    }

    CONTAINS_INTENTS: dict[str, tuple[list[str], float]] = {
        "small_talk": (
            [
                "que puedes hacer",
                "que sabes hacer",
                "quien eres",
                "ayuda",
            ],
            0.98,
        ),
        "self_improve": (
            [
                "puedes mejorarte",
                "puedes mejorarte a ti misma",
                "puedes mejorarte sola",
                "puedes auto mejorarte",
                "puedes automejorarte",
                "puedes evolucionar",
                "eres capaz de mejorarte",
                "eres capaz de mejorarte sola",
                "mejorate",
                "quiero que te mejores",
                "aplica tu siguiente mejora",
                "vamos con tu siguiente mejora",
                "aplica la siguiente mejora",
                "quiero mejorarte",
            ],
            0.96,
        ),
        "self_review": (
            [
                "como podriamos mejorarte",
                "como mejorarte",
                "que te falta",
                "en que fallas",
                "hazte una autoevaluacion",
                "autoevaluacion",
                "como ser mas estable",
                "que necesitas mejorar",
            ],
            0.96,
        ),
        "guide_improvement": (
            [
                "guiame",
                "guia me",
                "orientame",
                "dime los pasos",
                "quiero los pasos",
                "explicame los pasos",
                "como seguimos",
                "como hacerlo",
                "guiame con la mejora",
            ],
            0.95,
        ),
        "propose_changes": (
            [
                "proponme cambios",
                "proponer cambios",
                "propon cambios",
                "muestrame cambios",
                "dime que cambiarias",
                "que tocarias",
                "que vas a cambiar",
                "prepara el cambio",
                "prepara los cambios",
                "ensename el plan",
                "muestrame el plan",
            ],
            0.95,
        ),
        "apply_prepared_improvement": (
            [
                "aplica los cambios",
                "aplica el cambio",
                "ejecuta el cambio",
                "haz el cambio",
                "haz los cambios",
                "aplica la mejora",
                "ejecuta la mejora",
                "implementa la mejora",
            ],
            0.95,
        ),
        "explain_generated_code": (
            [
                "explicame el codigo",
                "explica el codigo",
                "explica lo que has generado",
                "explicame lo que has generado",
                "explícamelo",
                "explicamelo",
                "desglosalo",
                "desglósalo",
                "no entiendo el codigo",
                "no entiendo el código",
                "que hace ese codigo",
                "qué hace ese código",
                "que hace este codigo",
                "qué hace este código",
                "paso a paso",
                "linea por linea",
                "línea por línea",
                "hazlo mas facil",
                "hazlo más fácil",
            ],
            0.97,
        ),
        "adapt_generated_code": (
            [
                "adaptalo a mi caso",
                "adáptalo a mi caso",
                "adaptalo",
                "adáptalo",
                "hazme uno parecido",
                "hazme algo parecido",
                "hazme otro parecido",
                "modificalo",
                "modifícalo",
                "ajustalo",
                "ajústalo",
                "personalizalo",
                "personalízalo",
            ],
            0.96,
        ),
        "generate_code_request": (
            [
                "genera codigo",
                "dame codigo",
                "proponme codigo",
                "crea un script",
                "genera un script",
                "hazme un script",
                "dame un script",
                "creame un script",
                "script bash",
                "script powershell",
                "script python",
                "script cmd",
                "script bat",
                "archivo .bat",
            ],
            0.96,
        ),
    }

    def parse(self, user_text: str) -> ParsedIntent:
        text = user_text.strip()
        lowered = text.lower().strip()
        normalized = self._normalize_text(text)

        if not text:
            return ParsedIntent(intent="unknown", confidence=0.0)

        exact_match = self._match_exact_intent(normalized)
        if exact_match is not None:
            return exact_match

        contains_match = self._match_contains_intent(normalized)
        if contains_match is not None:
            # enriquecemos explicación/adaptación/generación
            if contains_match.intent == "explain_generated_code":
                contains_match.extra = self._extract_code_explanation_mode(normalized)

            if contains_match.intent == "adapt_generated_code":
                contains_match.extra = self._extract_code_adaptation_hints(text, normalized)

            if contains_match.intent == "generate_code_request":
                contains_match.extra = self._extract_code_generation_hints(text, normalized)

            return contains_match

        structured_handlers = [
            self._parse_group_txt_into_folder,
            self._parse_group_folders_into_folder,
            self._parse_organize,
            self._parse_list_directory,
            self._parse_make_dir_with_txt,
            self._parse_make_dir,
            self._parse_read_text_file,
            self._parse_delete_file,
            self._parse_move_file,
            self._parse_rename_file,
        ]

        for handler in structured_handlers:
            result = handler(text, lowered, normalized)
            if result is not None:
                return result

        return ParsedIntent(intent="unknown", confidence=0.20)

    # =========================================================
    # HELPERS GENERALES
    # =========================================================

    def _normalize_text(self, text: str) -> str:
        text = text.lower().strip()
        replacements = {
            "á": "a",
            "é": "e",
            "í": "i",
            "ó": "o",
            "ú": "u",
        }
        for src, dst in replacements.items():
            text = text.replace(src, dst)
        return text

    def _pretty_base_name(self, base: str) -> str:
        names = {
            "desktop": "Escritorio",
            "documents": "Documentos",
            "downloads": "Descargas",
        }
        return names.get(base, base)

    def _extract_base(self, normalized: str) -> Optional[str]:
        if any(x in normalized for x in ["escritorio", "desktop"]):
            return "desktop"
        if any(x in normalized for x in ["descargas", "downloads", "descarga"]):
            return "downloads"
        if any(x in normalized for x in ["documentos", "documents", "documento"]):
            return "documents"
        return None

    def _extract_source_base(self, normalized: str) -> Optional[str]:
        return self._extract_base(normalized)

    def _extract_destination_base(self, normalized: str) -> Optional[str]:
        if " a descargas" in normalized or " a la carpeta descargas" in normalized:
            return "downloads"
        if " a documentos" in normalized or " a la carpeta documentos" in normalized:
            return "documents"
        if " al escritorio" in normalized or " a escritorio" in normalized:
            return "desktop"
        return None

    def _match_exact_intent(self, normalized: str) -> Optional[ParsedIntent]:
        for intent, (patterns, confidence) in self.EXACT_INTENTS.items():
            if normalized in patterns:
                return ParsedIntent(intent=intent, confidence=confidence)
        return None

    def _match_contains_intent(self, normalized: str) -> Optional[ParsedIntent]:
        for intent, (patterns, confidence) in self.CONTAINS_INTENTS.items():
            if any(p in normalized for p in patterns):
                return ParsedIntent(intent=intent, confidence=confidence)
        return None

    def _extract_code_explanation_mode(self, normalized: str) -> dict[str, Any]:
        mode = "normal"

        if "linea por linea" in normalized or "línea por línea" in normalized:
            mode = "line_by_line"
        elif "paso a paso" in normalized:
            mode = "step_by_step"
        elif "mas facil" in normalized or "más fácil" in normalized or "no entiendo" in normalized:
            mode = "easy"

        return {"explanation_mode": mode}

    def _extract_code_generation_hints(self, text: str, normalized: str) -> dict[str, Any]:
        language = "python"

        if "powershell" in normalized:
            language = "powershell"
        elif "bash" in normalized or "shell" in normalized:
            language = "bash"
        elif any(x in normalized for x in ["cmd", ".bat", " bat", "batch"]):
            language = "batch"
        elif "python" in normalized:
            language = "python"

        topic = "generic_script"
        if any(x in normalized for x in ["conversacion", "conversación", "guia", "guía"]):
            topic = "natural_conversation"
        elif "archivo" in normalized or "txt" in normalized:
            topic = "files"

        return {
            "language": language,
            "topic": topic,
            "source_user_text": text,
        }

    def _extract_code_adaptation_hints(self, text: str, normalized: str) -> dict[str, Any]:
        hints: dict[str, Any] = {
            "adaptation_requested": True,
            "source_user_text": text,
        }

        if "bash" in normalized:
            hints["target_language"] = "bash"
        elif "powershell" in normalized:
            hints["target_language"] = "powershell"
        elif any(x in normalized for x in ["cmd", ".bat", " bat", "batch"]):
            hints["target_language"] = "batch"
        elif "python" in normalized:
            hints["target_language"] = "python"

        if "mi caso" in normalized:
            hints["adaptation_scope"] = "custom_case"
        elif "parecido" in normalized:
            hints["adaptation_scope"] = "similar"
        else:
            hints["adaptation_scope"] = "general"

        return hints

    # =========================================================
    # PARSERS ESTRUCTURADOS
    # =========================================================

    def _parse_group_txt_into_folder(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_group_txt_into_folder(normalized):
            return None

        base = self._extract_base(normalized) or "desktop"
        destination_folder_name = self._extract_group_destination_folder_name(text)

        if not destination_folder_name:
            return None

        return ParsedIntent(
            intent="group_txt_into_folder",
            confidence=0.93,
            target_base=base,
            target_path=str(BASE_PATHS[base]),
            folder_name=destination_folder_name,
            extra={
                "destination_folder_name": destination_folder_name,
                "group_kind": "txt",
            },
        )

    def _parse_group_folders_into_folder(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_group_folders_into_folder(normalized):
            return None

        base = self._extract_base(normalized) or "desktop"
        destination_folder_name = self._extract_group_destination_folder_name(text)

        if not destination_folder_name:
            return None

        return ParsedIntent(
            intent="group_folders_into_folder",
            confidence=0.93,
            target_base=base,
            target_path=str(BASE_PATHS[base]),
            folder_name=destination_folder_name,
            extra={
                "destination_folder_name": destination_folder_name,
                "group_kind": "folders",
            },
        )

    def _parse_organize(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_organize(normalized):
            return None

        base = self._extract_base(normalized) or "desktop"
        return ParsedIntent(
            intent="organize_folder",
            confidence=0.95,
            target_base=base,
            target_path=str(BASE_PATHS[base]),
        )

    def _parse_list_directory(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_list(normalized):
            return None

        base = self._extract_base(normalized) or "desktop"
        folder_target = self._extract_list_target(text)

        if folder_target:
            folder_path = BASE_PATHS[base] / folder_target
            return ParsedIntent(
                intent="list_directory",
                confidence=0.94,
                target_base=base,
                target_path=str(folder_path),
                folder_name=folder_target,
            )

        return ParsedIntent(
            intent="list_directory",
            confidence=0.94,
            target_base=base,
            target_path=str(BASE_PATHS[base]),
        )

    def _parse_make_dir_with_txt(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_create_folder_and_txt(normalized):
            return None

        folder_name = self._extract_folder_name(text) or "NuevaCarpeta"
        base = self._extract_base(normalized) or "desktop"
        folder_path = BASE_PATHS[base] / folder_name

        return ParsedIntent(
            intent="make_dir_with_txt",
            confidence=0.91,
            target_base=base,
            target_path=str(folder_path),
            folder_name=folder_name,
            file_name="nota.txt",
            content="Archivo creado por Local AI Assistant.",
            extra={"file_path": str(folder_path / "nota.txt")},
        )

    def _parse_make_dir(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_create_folder(normalized):
            return None

        folder_name = self._extract_folder_name(text) or "NuevaCarpeta"
        base = self._extract_base(normalized) or "desktop"
        folder_path = BASE_PATHS[base] / folder_name

        return ParsedIntent(
            intent="make_dir",
            confidence=0.91,
            target_base=base,
            target_path=str(folder_path),
            folder_name=folder_name,
        )

    def _parse_read_text_file(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_read_txt(normalized):
            return None

        file_name = self._extract_file_name(text)
        base = self._extract_base(normalized)

        if not file_name:
            guessed = self._extract_possible_txt_name(text)
            if guessed:
                file_name = guessed

        if not file_name and not base:
            return ParsedIntent(
                intent="clarify_read_text_file_location",
                confidence=0.90,
                clarification={
                    "kind": "read_text_file_location",
                    "message": (
                        "Claro. ¿Dónde quieres que lo busque? "
                        "Puedes decirme: Escritorio, Documentos o Descargas."
                    ),
                    "options": ["Escritorio", "Documentos", "Descargas"],
                },
            )

        if not file_name and base:
            pretty_base = self._pretty_base_name(base)
            return ParsedIntent(
                intent="clarify_read_text_file_name",
                confidence=0.90,
                target_base=base,
                clarification={
                    "kind": "read_text_file_name",
                    "message": (
                        f"Vale. Buscaré en {pretty_base}. "
                        "Ahora dime cómo se llama el archivo .txt."
                    ),
                    "options": [],
                },
            )

        if file_name and not base:
            return ParsedIntent(
                intent="clarify_read_text_file_location",
                confidence=0.90,
                file_name=file_name,
                clarification={
                    "kind": "read_text_file_location",
                    "message": (
                        f"Vale, quieres que lea '{file_name}'. "
                        "¿Dónde quieres que lo busque? "
                        "Puedes decirme: Escritorio, Documentos o Descargas."
                    ),
                    "options": ["Escritorio", "Documentos", "Descargas"],
                },
            )

        return ParsedIntent(
            intent="read_text_file",
            confidence=0.91,
            target_base=base,
            target_path=str(BASE_PATHS[base] / file_name),
            file_name=file_name,
        )

    def _parse_delete_file(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_delete_file(normalized):
            return None

        base = self._extract_base(normalized)
        file_name = self._extract_delete_file_name(text)
        folder_name = self._extract_delete_folder_name(text)
        resolved_base = base or "desktop"

        if file_name:
            return ParsedIntent(
                intent="delete_file",
                confidence=0.90,
                target_base=resolved_base,
                target_path=str(BASE_PATHS[resolved_base] / file_name),
                file_name=file_name,
                extra={
                    "delete_kind": "file",
                    "mode": "trash",
                },
            )

        if folder_name:
            return ParsedIntent(
                intent="delete_file",
                confidence=0.90,
                target_base=resolved_base,
                target_path=str(BASE_PATHS[resolved_base] / folder_name),
                folder_name=folder_name,
                extra={
                    "delete_kind": "folder",
                    "mode": "trash",
                },
            )

        return None

    def _parse_move_file(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_move_file(normalized):
            return None

        file_name = self._extract_quoted_or_named_file(text)
        dest_base = self._extract_destination_base(normalized)
        src_base = self._extract_source_base(normalized) or "desktop"

        if not file_name or not dest_base:
            return None

        return ParsedIntent(
            intent="move_file",
            confidence=0.87,
            target_base=src_base,
            target_path=str(BASE_PATHS[src_base] / file_name),
            file_name=file_name,
            extra={"destination_path": str(BASE_PATHS[dest_base] / file_name)},
        )

    def _parse_rename_file(
        self, text: str, lowered: str, normalized: str
    ) -> Optional[ParsedIntent]:
        if not self._is_rename_file(normalized):
            return None

        file_name, new_name = self._extract_rename_parts(text)
        base = self._extract_base(normalized) or "desktop"

        if not file_name or not new_name:
            return None

        return ParsedIntent(
            intent="rename_file",
            confidence=0.87,
            target_base=base,
            target_path=str(BASE_PATHS[base] / file_name),
            file_name=file_name,
            new_name=new_name,
            extra={"destination_path": str(BASE_PATHS[base] / new_name)},
        )

    # =========================================================
    # DETECCIÓN DE INTENCIONES
    # =========================================================

    def _is_organize(self, normalized: str) -> bool:
        patterns = [
            "organiza",
            "organizame",
            "ordena",
            "ordename",
            "organiza el escritorio",
            "organiza documentos",
            "organiza descargas",
        ]
        return any(x in normalized for x in patterns)

    def _is_list(self, normalized: str) -> bool:
        patterns = [
            "lista",
            "listame",
            "listar",
            "contenido",
            "que hay",
            "ensename lo que hay",
            "muestrame lo que hay",
            "muestrame archivos",
            "mostrar archivos",
            "ver contenido",
            "que tengo",
            "que hay en",
            "mirame el escritorio",
            "mira el escritorio",
            "revisame el escritorio",
            "revisa el escritorio",
            "mirame documentos",
            "revisame documentos",
            "mirame descargas",
            "revisame descargas",
            "a ver que hay en",
            "echale un ojo a",
        ]
        return any(x in normalized for x in patterns)

    def _is_create_folder(self, normalized: str) -> bool:
        patterns = [
            "crea una carpeta",
            "creame una carpeta",
            "haz una carpeta",
            "hazme una carpeta",
            "crea la carpeta",
            "creame la carpeta",
            "preparame una carpeta",
            "prepara una carpeta",
        ]
        return any(x in normalized for x in patterns)

    def _is_create_folder_and_txt(self, normalized: str) -> bool:
        return (
            "txt dentro" in normalized
            or "con un txt dentro" in normalized
            or "y un txt dentro" in normalized
        ) and self._is_create_folder(normalized)

    def _is_read_txt(self, normalized: str) -> bool:
        read_patterns = [
            "lee",
            "leeme",
            "muestrame el txt",
            "mostrar el txt",
            "abre el txt",
            "abrir txt",
            "leer txt",
            "archivo de texto",
            ".txt",
            "abre ",
            "muestra ",
            "ver ",
            "ensename ",
            "mirame ",
            "revisame ",
            "buscame ",
            "a ver si hay",
            "mira si hay",
            "revisa si hay",
            "comprueba si hay",
        ]
        return any(x in normalized for x in read_patterns)

    def _is_move_file(self, normalized: str) -> bool:
        patterns = [
            "mueve",
            "mueveme",
            "lleva",
            "llevalo",
            "envialo",
            "mandalo a",
        ]
        return any(x in normalized for x in patterns)

    def _is_rename_file(self, normalized: str) -> bool:
        patterns = [
            "renombra",
            "cambiale el nombre",
            "cambia el nombre",
        ]
        return any(x in normalized for x in patterns)

    def _is_delete_file(self, normalized: str) -> bool:
        patterns = [
            "borra",
            "borrame",
            "borra el archivo",
            "borra la carpeta",
            "borrame el archivo",
            "borrame la carpeta",
            "elimina",
            "elimina el archivo",
            "elimina la carpeta",
            "eliminame el archivo",
            "eliminame la carpeta",
            "quita",
            "quita el archivo",
            "quita la carpeta",
            "manda a la papelera",
            "mueve a la papelera",
            "envia a la papelera",
        ]
        return any(x in normalized for x in patterns)

    def _is_group_txt_into_folder(self, normalized: str) -> bool:
        phrases = [
            "organiza todos los txt en una carpeta",
            "organiza los txt en una carpeta",
            "organizar todos los txt en una carpeta",
            "organizar los txt en una carpeta",
            "organizame todos los txt en una carpeta",
            "organizame los txt en una carpeta",
            "organizarme todos los txt en una carpeta",
            "organizarme los txt en una carpeta",
            "podrias organizarme todos los txt en una carpeta",
            "podrias organizar los txt en una carpeta",
            "mete todos los txt en una carpeta",
            "mete los txt en una carpeta",
            "mueve todos los txt a una carpeta",
            "mueve los txt a una carpeta",
            "pon todos los txt en una carpeta",
            "pon los txt en una carpeta",
            "guarda los txt en una carpeta",
            "organiza todos los txt del escritorio en una carpeta",
            "organiza los txt del escritorio en una carpeta",
            "organizame todos los txt del escritorio en una carpeta",
            "organizarme todos los txt del escritorio en una carpeta",
            "podrias organizarme todos los txt del escritorio en una carpeta",
            "mete todos los txt del escritorio en una carpeta",
            "mueve todos los txt del escritorio a una carpeta",
        ]
        return any(x in normalized for x in phrases)

    def _is_group_folders_into_folder(self, normalized: str) -> bool:
        phrases = [
            "organiza todas las carpetas en una carpeta",
            "organiza las carpetas en una carpeta",
            "organizar todas las carpetas en una carpeta",
            "organizar las carpetas en una carpeta",
            "organizame todas las carpetas en una carpeta",
            "organizame las carpetas en una carpeta",
            "organizarme todas las carpetas en una carpeta",
            "organizarme las carpetas en una carpeta",
            "podrias organizarme todas las carpetas en una carpeta",
            "podrias organizar las carpetas en una carpeta",
            "mete todas las carpetas en una carpeta",
            "mete las carpetas en una carpeta",
            "mueve todas las carpetas a una carpeta",
            "mueve las carpetas a una carpeta",
            "pon todas las carpetas en una carpeta",
            "pon las carpetas en una carpeta",
            "guarda las carpetas en una carpeta",
            "organiza todas las carpetas del escritorio en una carpeta",
            "organizame todas las carpetas del escritorio en una carpeta",
            "organizarme todas las carpetas del escritorio en una carpeta",
            "podrias organizarme todas las carpetas del escritorio en una carpeta",
        ]
        return any(x in normalized for x in phrases)

    # =========================================================
    # EXTRACCIÓN DE DATOS
    # =========================================================

    def _extract_folder_name(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:llamada|llamado)\s+(.+)$",
            r"crea(?:me)?\s+la\s+carpeta\s+(.+)$",
            r"créame\s+la\s+carpeta\s+(.+)$",
            r"hazme\s+una\s+carpeta\s+(.+)$",
            r"haz\s+una\s+carpeta\s+(.+)$",
            r"crea(?:me)?\s+una\s+carpeta\s+(.+)$",
            r"créame\s+una\s+carpeta\s+(.+)$",
            r"preparame\s+una\s+carpeta\s+(.+)$",
            r"prepárame\s+una\s+carpeta\s+(.+)$",
        ]
        return self._extract_clean_value(
            text,
            patterns,
            stop_words=r"\b(?:en|del|de|desde|para|por|escritorio|documentos|descargas)\b.*$",
        )

    def _extract_list_target(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:contenido|archivos|lo que hay)\s+de\s+(.+)$",
            r"(?:contenido|archivos|lo que hay)\s+en\s+(.+)$",
            r"lista\s+la\s+carpeta\s+(.+)$",
            r"listame\s+la\s+carpeta\s+(.+)$",
            r"mu[eé]strame\s+la\s+carpeta\s+(.+)$",
            r"mostrar\s+la\s+carpeta\s+(.+)$",
            r"ens[eé]ñame\s+la\s+carpeta\s+(.+)$",
            r"mira\s+la\s+carpeta\s+(.+)$",
            r"revisa\s+la\s+carpeta\s+(.+)$",
        ]
        return self._extract_clean_value(
            text,
            patterns,
            stop_words=r"\b(?:escritorio|documentos|descargas)\b$",
        )

    def _extract_file_name(self, text: str) -> Optional[str]:
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
        if quoted:
            q = quoted[0]
            value = (q[0] or q[1]).strip()
            if value.lower().endswith(".txt"):
                return value
            if "." not in value:
                return f"{value}.txt"

        explicit_txt = re.search(
            r"([A-Za-z0-9_\-\s\.\(\)\[\]]+\.txt)\b",
            text,
            flags=re.IGNORECASE,
        )
        if explicit_txt:
            return explicit_txt.group(1).strip()

        patterns = [
            r"(?:lee|léeme|leeme|abre|abrir|muestra|muéstrame|muestrame|ver|enséñame|enseñame|mirame|mírame|revisame|revísame|buscame|búscame)\s+(?:el\s+)?(?:archivo\s+)?(?:txt\s+)?([A-Za-z0-9_\-\s\(\)\[\]]+)",
            r"(?:archivo\s+de\s+texto)\s+([A-Za-z0-9_\-\s\(\)\[\]]+)",
            r"(?:txt)\s+([A-Za-z0-9_\-\s\(\)\[\]]+)",
            r"(?:que\s+se\s+llame|llamado|llamada)\s+([A-Za-z0-9_\-\s\(\)\[\]]+)",
        ]
        stop_words = (
            r"\b(?:del|de|en|desde|para|por|el|la|los|las|escritorio|documentos|descargas|porfavor|por favor|si hay)\b.*$"
        )

        value = self._extract_clean_value(text, patterns, stop_words=stop_words)
        if not value:
            return None

        if value.lower().endswith(".txt"):
            return value
        if "." not in value:
            return f"{value}.txt"
        return value

    def _extract_possible_txt_name(self, text: str) -> Optional[str]:
        patterns = [
            r"txt\s+que\s+se\s+llame\s+([A-Za-z0-9_\-\.\s]+)",
            r"archivo\s+que\s+se\s+llame\s+([A-Za-z0-9_\-\.\s]+)",
            r"se\s+llame\s+([A-Za-z0-9_\-\.\s]+)",
            r"llamado\s+([A-Za-z0-9_\-\.\s]+)",
            r"llamada\s+([A-Za-z0-9_\-\.\s]+)",
        ]
        value = self._extract_clean_value(
            text,
            patterns,
            stop_words=r"\b(?:del|de|en|desde|para|por|el|la|los|las|escritorio|documentos|descargas)\b.*$",
        )
        if not value:
            return None
        if not value.lower().endswith(".txt"):
            value += ".txt"
        return value

    def _extract_quoted_or_named_file(self, text: str) -> Optional[str]:
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
        if quoted:
            q = quoted[0]
            return (q[0] or q[1]).strip()

        match = re.search(
            r"([A-Za-z0-9_\-\s\.\(\)\[\]]+\.[A-Za-z0-9]+)\b",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip()

        return None

    def _extract_rename_parts(self, text: str) -> tuple[Optional[str], Optional[str]]:
        patterns = [
            r"renombra\s+(.+?)\s+a\s+(.+)$",
            r"cambia(?:le)?\s+el\s+nombre\s+a\s+(.+)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue

            if "renombra" in pattern:
                old_name = match.group(1).strip().strip('"').strip("'")
                new_name = match.group(2).strip().strip('"').strip("'")
                return old_name or None, new_name or None

            new_name = match.group(1).strip().strip('"').strip("'")
            return None, new_name or None

        return None, None

    def _extract_delete_file_name(self, text: str) -> Optional[str]:
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
        if quoted:
            q = quoted[0]
            value = (q[0] or q[1]).strip()
            if "." in value:
                return value

        explicit_file = re.search(
            r"([A-Za-z0-9_\-\s\.\(\)\[\]]+\.[A-Za-z0-9]+)\b",
            text,
            flags=re.IGNORECASE,
        )
        if explicit_file:
            return explicit_file.group(1).strip()

        patterns = [
            r"(?:borra|borrame|elimina|eliminame|quita|manda a la papelera|mueve a la papelera|envia a la papelera)\s+(?:el\s+)?(?:archivo\s+)?([A-Za-z0-9_\-\s\.\(\)\[\]]+\.[A-Za-z0-9]+)",
            r"(?:archivo)\s+([A-Za-z0-9_\-\s\.\(\)\[\]]+\.[A-Za-z0-9]+)",
            r"(?:txt)\s+([A-Za-z0-9_\-\s\(\)\[\]]+)",
        ]
        stop_words = (
            r"\b(?:del|de|en|desde|para|por|el|la|los|las|escritorio|documentos|descargas|papelera)\b.*$"
        )

        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue

            candidate = match.group(1).strip().strip('"').strip("'")
            candidate = re.sub(stop_words, "", candidate, flags=re.IGNORECASE).strip()
            candidate = re.sub(r"\s+", " ", candidate).strip()

            if not candidate:
                continue

            if "." not in candidate and "txt" in pattern:
                return f"{candidate}.txt"
            return candidate

        return None

    def _extract_delete_folder_name(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:borra|borrame|elimina|eliminame|quita)\s+(?:la\s+)?carpeta\s+(.+)$",
            r"(?:manda a la papelera|mueve a la papelera|envia a la papelera)\s+(?:la\s+)?carpeta\s+(.+)$",
        ]
        return self._extract_clean_value(
            text,
            patterns,
            stop_words=r"\b(?:del|de|en|desde|para|por|escritorio|documentos|descargas|papelera)\b.*$",
            allow_dots=False,
        )

    def _extract_group_destination_folder_name(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:carpeta\s+llamada|carpeta\s+que\s+se\s+llame)\s+(.+)$",
            r"(?:en\s+una\s+carpeta\s+llamada)\s+(.+)$",
            r"(?:en\s+una\s+carpeta)\s+(.+)$",
            r"(?:a\s+una\s+carpeta\s+llamada)\s+(.+)$",
            r"(?:a\s+una\s+carpeta)\s+(.+)$",
        ]
        return self._extract_clean_value(
            text,
            patterns,
            stop_words=r"\b(?:del|de|en|desde|para|por|escritorio|documentos|descargas)\b.*$",
        )

    def _extract_clean_value(
        self,
        text: str,
        patterns: list[str],
        stop_words: Optional[str] = None,
        allow_dots: bool = True,
    ) -> Optional[str]:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue

            value = match.group(1).strip().strip('"').strip("'")

            if stop_words:
                value = re.sub(stop_words, "", value, flags=re.IGNORECASE).strip()

            value = re.sub(r"\s+", " ", value).strip()

            if not value:
                continue

            if not allow_dots and "." in value:
                continue

            return value

        return None