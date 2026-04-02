from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from apps.agent.intent_parser import BASE_PATHS, IntentParser
from apps.ml.infer import IntentMLPredictor
from apps.tools.fuzzy_files import find_similar_txt_files
from apps.tools.safe_paths import is_safe_path


@dataclass
class PolicyDecision:
    decision: str = "allow"
    reason: str = ""


@dataclass
class AgentResult:
    message: str
    action: str
    target_path: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)
    policy: PolicyDecision = field(default_factory=PolicyDecision)


class LocalAgent:
    def __init__(self) -> None:
        self.parser = IntentParser()
        self.ml_predictor = IntentMLPredictor()
        self.memory: dict[str, Any] = {
            "last_user_text": None,
            "last_action": None,
            "pending_clarification": None,
            "pending_confirmation": None,
            "pending_improvement": None,
            "pending_data": {},
            "recent_history": [],
            "semantic_memory": {
                "last_folder": None,
                "last_file": None,
                "last_location": None,
                "last_listing": None,
                "last_created_folder": None,
                "last_read_file": None,
                "last_listed_location": None,
                "last_referenced_entity": None,
               
            },
            "conversation_bookmarks": {},
            "generated_help": None,
            "generated_code": None,
            "last_user_code": None,
            "learned_code_patterns": [],
        }

    def handle(self, user_text: str) -> AgentResult:
        user_text = user_text.strip()

        if not user_text:
            result = AgentResult(
                message="No me has dicho nada. Dime qué necesitas y te ayudo.",
                action="small_talk",
                details={"confidence": 1.0},
            )
            self._remember_turn(user_text, result.action, result)
            return result

        pending_result = self._try_resolve_pending_state(user_text)
        if pending_result is not None:
            self._remember_turn(user_text, pending_result.action, pending_result)
            return pending_result

        # --- NUEVA CAPA: continuidad conversacional ---
        continuity_result = self._try_continuity_request(user_text)
        if continuity_result is not None:
            self._remember_turn(user_text, continuity_result.action, continuity_result)
            return continuity_result
        # --- fin nueva capa ---

        natural_result = self._try_natural_conversation_request(user_text)
        if natural_result is not None:
            self._remember_turn(user_text, natural_result.action, natural_result)
            return natural_result

        bookmark_result = self._try_conversation_bookmark_request(user_text)
        if bookmark_result is not None:
            self._remember_turn(user_text, bookmark_result.action, bookmark_result)
            return bookmark_result

        memory_result = self._try_conversational_memory_request(user_text)
        if memory_result is not None:
            self._remember_turn(user_text, memory_result.action, memory_result)
            return memory_result

        reference_result = self._try_reference_based_request(user_text)
        if reference_result is not None:
            self._remember_turn(user_text, reference_result.action, reference_result)
            return reference_result

        user_code_result = self._try_explain_user_code_request(user_text)
        if user_code_result is not None:
            self._remember_turn(user_text, user_code_result.action, user_code_result)
            return user_code_result

        guidance_result = self._try_direct_guidance_request(user_text)
        if guidance_result is not None:
            self._remember_turn(user_text, guidance_result.action, guidance_result)
            return guidance_result

        dev_help_result = self._try_local_dev_help_request(user_text)
        if dev_help_result is not None:
            self._remember_turn(user_text, dev_help_result.action, dev_help_result)
            return dev_help_result

        code_help_result = self._try_generate_code_request(user_text)
        if code_help_result is not None:
            self._remember_turn(user_text, code_help_result.action, code_help_result)
            return code_help_result

        direct_listing_result = self._try_direct_listing_request(user_text)
        if direct_listing_result is not None:
            self._remember_turn(user_text, direct_listing_result.action, direct_listing_result)
            return direct_listing_result

        parsed = self.parser.parse(user_text)

        if parsed.intent == "greeting":
            result = self._handle_greeting(user_text, parsed.confidence)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "gratitude":
            result = self._handle_gratitude(user_text, parsed.confidence)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "short_positive_feedback":
            result = self._handle_positive_feedback(user_text, parsed.confidence)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "conversation_close":
            result = self._handle_conversation_close(user_text, parsed.confidence)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "small_talk":
            result = self._handle_small_talk(user_text, parsed.confidence)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "unknown" or parsed.confidence < 0.55:
            parsed = self._maybe_use_ml_prediction(user_text, parsed)

        if parsed.intent == "unknown":
            result = self._handle_soft_unknown(user_text, parsed.confidence)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "confirm_yes":
            result = AgentResult(
                message="Ahora mismo no tengo ninguna acción pendiente para confirmar.",
                action="unknown",
                details={"confidence": parsed.confidence},
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "confirm_strong_yes":
            result = AgentResult(
                message="No tengo ninguna confirmación reforzada pendiente en este momento.",
                action="unknown",
                details={"confidence": parsed.confidence},
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "confirm_no":
            result = AgentResult(
                message="Vale, lo dejamos ahí.",
                action="unknown",
                details={"confidence": parsed.confidence},
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "self_improve":
            result = self._handle_self_improve()
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "self_review":
            result = self._handle_self_review()
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "guide_improvement":
            result = self._handle_guide_improvement()
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "propose_changes":
            result = self._handle_propose_changes()
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "apply_prepared_improvement":
            result = self._handle_apply_prepared_improvement()
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "clarify_read_text_file_location":
            clarification = parsed.clarification or {}
            clarification["suggestions"] = self._get_location_suggestions()

            self.memory["pending_clarification"] = "read_text_file_location"
            self.memory["pending_data"] = {
                "file_name": getattr(parsed, "file_name", None),
            }

            result = AgentResult(
                message=clarification.get(
                    "message",
                    "Necesito saber en qué ubicación quieres que lo busque.",
                ),
                action=parsed.intent,
                details={
                    "confidence": parsed.confidence,
                    "clarification": clarification,
                },
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "clarify_read_text_file_name":
            clarification = parsed.clarification or {}

            self.memory["pending_clarification"] = "read_text_file_name"
            self.memory["pending_data"] = {
                "target_base": getattr(parsed, "target_base", None),
            }

            result = AgentResult(
                message=clarification.get(
                    "message",
                    "Dime el nombre del archivo para poder buscarlo.",
                ),
                action=parsed.intent,
                details={
                    "confidence": parsed.confidence,
                    "clarification": clarification,
                    "target_base": getattr(parsed, "target_base", None),
                },
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "list_directory":
            result = self._handle_list_directory(parsed)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "read_text_file":
            result = self._handle_read_text_file(parsed)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "group_txt_into_folder":
            result = self._build_group_txt_into_folder_preview(parsed)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "group_folders_into_folder":
            result = self._build_group_folders_into_folder_preview(parsed)
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "delete_file":
            result = self._build_delete_preview(
                target_path=parsed.target_path,
                confidence=parsed.confidence,
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "make_dir":
            result = self._build_risk_managed_preview(
                parsed=parsed,
                action_name="make_dir",
                message=f"Vale, quieres que cree la carpeta '{Path(parsed.target_path).name}'.",
                preview={
                    "dry_run": True,
                    "action": "make_dir",
                    "target_path": parsed.target_path,
                    "would_create": not Path(parsed.target_path).exists(),
                },
                extra_details={},
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "make_dir_with_txt":
            result = self._build_risk_managed_preview(
                parsed=parsed,
                action_name="make_dir_with_txt",
                message=(
                    f"Vale, quieres que cree la carpeta "
                    f"'{Path(parsed.target_path).name}' con un archivo de texto dentro."
                ),
                preview={
                    "dry_run": True,
                    "action": "make_dir_with_txt",
                    "target_path": parsed.target_path,
                    "file_path": parsed.extra.get("file_path"),
                },
                extra_details={
                    "content": getattr(parsed, "content", None),
                    "extra": parsed.extra,
                },
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "move_file":
            result = self._build_risk_managed_preview(
                parsed=parsed,
                action_name="move_file",
                message=(
                    f"Vale, quieres mover "
                    f"'{Path(parsed.target_path).name}' a "
                    f"'{Path(parsed.extra['destination_path']).parent.name}'."
                ),
                preview={
                    "dry_run": True,
                    "action": "move_file",
                    "target_path": parsed.target_path,
                    "destination_path": parsed.extra["destination_path"],
                },
                extra_details={
                    "extra": parsed.extra,
                },
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "rename_file":
            result = self._build_risk_managed_preview(
                parsed=parsed,
                action_name="rename_file",
                message=(
                    f"Vale, quieres renombrar "
                    f"'{Path(parsed.target_path).name}' a '{parsed.new_name}'."
                ),
                preview={
                    "dry_run": True,
                    "action": "rename_file",
                    "target_path": parsed.target_path,
                    "destination_path": parsed.extra["destination_path"],
                },
                extra_details={
                    "new_name": getattr(parsed, "new_name", None),
                    "extra": parsed.extra,
                },
            )
            self._remember_turn(user_text, result.action, result)
            return result

        if parsed.intent == "organize_folder":
            policy = self._check_safe_target(parsed.target_path)
            path = Path(parsed.target_path)
            preview = self._preview_organize(path)

            risk = self._classify_action_risk(
                action_name="organize_folder",
                target_path=parsed.target_path,
                extra={"preview": preview},
            )

            if risk["decision"] == "deny":
                result = AgentResult(
                    message="No puedo preparar esa organización porque esa acción no está permitida.",
                    action="organize_folder_denied",
                    target_path=parsed.target_path,
                    details={
                        "confidence": parsed.confidence,
                        "preview": preview,
                        "risk": risk,
                    },
                    policy=PolicyDecision(decision="deny", reason=risk["reason"]),
                )
                self._remember_turn(user_text, result.action, result)
                return result

            result = self._create_preview_with_risk(
                action_name="organize_folder",
                message=f"Vale, quieres que organice la carpeta '{path.name}'.",
                target_path=parsed.target_path,
                confidence=parsed.confidence,
                preview=preview,
                extra_details={"effective_rules": {}},
                policy=policy,
                risk=risk,
            )
            self._remember_turn(user_text, result.action, result)
            return result

        result = self._handle_soft_unknown(user_text, parsed.confidence)
        self._remember_turn(user_text, result.action, result)
        return result

    # ─────────────────────────────────────────────
    # NUEVA CAPA: continuidad conversacional
    # ─────────────────────────────────────────────

    def _try_continuity_request(self, user_text: str) -> Optional[AgentResult]:
        """
        Detecta frases de continuidad, follow-up corto y referencias breves.
        Deja saludos, agradecimientos, feedback positivo y cierres claros
        al parser + handlers específicos.
        """
        lowered = self._normalize_text(user_text)
        pending = self.memory.get("pending_clarification")
        mem = self.memory.get("semantic_memory", {})

        parsed = self.parser.parse(user_text)
        if parsed.intent in {
            "greeting",
            "gratitude",
            "short_positive_feedback",
            "conversation_close",
        }:
            return None

        # ── 1. Agradecimiento ────────────────────────────────────────────────
        if self._is_continuity_phrase(lowered, kind="thanks"):
            last_entity = mem.get("last_referenced_entity")
            entity_hint = ""
            if last_entity:
                entity_hint = (
                    f" Recuerdo que lo último que mencionamos fue '{last_entity['name']}'."
                )
            return AgentResult(
                message=f"De nada.{entity_hint} Aquí sigo cuando quieras.",
                action="small_talk",
                details={"confidence": 0.99, "continuity": "thanks"},
            )

        # ── 2. Reconocimiento positivo ("genial", "perfecto", "ok") ──────────
        # CORRECCIÓN: se usa _is_continuity_phrase_exact para no capturar frases
        # de acción que empiecen por "vale ...", "ok ...", "bien ..." etc.
        if self._is_continuity_phrase_exact(lowered, kind="ack_positive"):
            return AgentResult(
                message="Perfecto. Dime qué quieres hacer ahora.",
                action="small_talk",
                details={"confidence": 0.99, "continuity": "ack_positive"},
            )

        # ── 3. Pausa temporal ("mañana seguimos") ────────────────────────────
        if self._is_continuity_phrase(lowered, kind="pause"):
            return AgentResult(
                message="Cuando quieras. Aquí estaré.",
                action="small_talk",
                details={"confidence": 0.99, "continuity": "pause"},
            )

        # ── 4. Despedida definitiva ──────────────────────────────────────────
        if self._is_continuity_phrase(lowered, kind="bye"):
            return AgentResult(
                message="Hasta luego. Fue un placer.",
                action="small_talk",
                details={"confidence": 0.99, "continuity": "bye"},
            )

        # ── 5. Orden de continuar ("hazlo", "adelante", "sigue") ─────────────
        if self._is_continuity_phrase(lowered, kind="go_ahead"):
            pending_conf = self.memory.get("pending_confirmation")
            if pending_conf and pending_conf.get("action_name"):
                action_name = pending_conf["action_name"]
                return AgentResult(
                    message=(
                        f"Entendido. Para confirmar '{action_name}' necesito que "
                        "me lo digas explícitamente: escribe 'sí' o 'confirmar'."
                    ),
                    action="clarify_go_ahead",
                    details={
                        "confidence": 0.97,
                        "continuity": "go_ahead",
                        "pending_action": action_name,
                    },
                )
            last_entity = mem.get("last_referenced_entity")
            if last_entity:
                return AgentResult(
                    message=(
                        f"¿Quieres hacer algo con '{last_entity['name']}'? "
                        "Dímelo con más detalle y lo preparo."
                    ),
                    action="small_talk",
                    details={"confidence": 0.96, "continuity": "go_ahead_no_pending"},
                )
            return None

        # ── 6. "Sí" / "no" suelto SIN pending_clarification activo ──────────
        if not pending and self._is_continuity_phrase(lowered, kind="bare_yes"):
            last_entity = mem.get("last_referenced_entity")
            if last_entity:
                return AgentResult(
                    message=(
                        f"Parece que confirmas algo sobre '{last_entity['name']}', "
                        "pero no tengo ninguna acción pendiente ahora mismo. "
                        "¿Qué quieres que haga con él?"
                    ),
                    action="small_talk",
                    details={"confidence": 0.95, "continuity": "bare_yes_no_pending"},
                )
            return AgentResult(
                message=(
                    "Recibo el 'sí', pero no tengo ninguna acción esperando confirmación. "
                    "Dime qué quieres hacer."
                ),
                action="small_talk",
                details={"confidence": 0.95, "continuity": "bare_yes_no_pending"},
            )

        if not pending and self._is_continuity_phrase(lowered, kind="bare_no"):
            return AgentResult(
                message="Vale, lo dejamos ahí. Dime qué quieres hacer.",
                action="small_talk",
                details={"confidence": 0.95, "continuity": "bare_no_no_pending"},
            )

        # ── 7. "Eso mismo" / selección ordinal sin pending ───────────────────
        if self._is_continuity_phrase(lowered, kind="that_one"):
            last_listing = mem.get("last_listing")
            if last_listing and last_listing.get("names"):
                names = last_listing["names"]
                ordinal_map = {
                    "la primera": 0, "el primero": 0, "primera": 0, "primero": 0,
                    "la segunda": 1, "el segundo": 1, "segunda": 1, "segundo": 1,
                    "la tercera": 2, "el tercero": 2, "tercera": 2, "tercero": 2,
                    "la cuarta": 3, "el cuarto": 3, "cuarta": 3, "cuarto": 3,
                }
                for phrase, idx in ordinal_map.items():
                    if phrase in lowered and idx < len(names):
                        selected = names[idx]
                        return AgentResult(
                            message=(
                                f"¿Te refieres a '{selected}'? "
                                "Dime qué quieres hacer con él."
                            ),
                            action="small_talk",
                            details={
                                "confidence": 0.97,
                                "continuity": "ordinal_selection",
                                "selected_name": selected,
                            },
                        )
            if "eso mismo" in lowered:
                last_entity = mem.get("last_referenced_entity")
                if last_entity:
                    return AgentResult(
                        message=(
                            f"Entendido, '{last_entity['name']}'. "
                            "¿Qué quieres que haga con él?"
                        ),
                        action="small_talk",
                        details={"confidence": 0.97, "continuity": "that_one"},
                    )

        return None

    def _is_continuity_phrase(self, lowered: str, kind: str) -> bool:
        """
        Clasifica frases de continuidad por tipo.
        Comprueba coincidencia exacta O substring (solo para frases > 4 chars).
        Para 'ack_positive' usar _is_continuity_phrase_exact en su lugar.
        """
        THANKS = {
            "gracias", "muchas gracias", "genial gracias", "perfecto gracias",
            "ok gracias", "vale gracias",
        }
        ACK_POSITIVE = {
            "genial", "perfecto", "estupendo", "muy bien", "bien", "ok", "okay",
            "de acuerdo", "entendido", "recibido", "vale", "venga vale",
        }
        PAUSE = {
            "manana seguimos", "hasta manana", "seguimos manana",
            "lo dejamos aqui", "lo dejamos por hoy", "seguimos luego",
            "continuamos despues", "continuamos manana",
        }
        BYE = {
            "adios", "hasta luego", "hasta pronto", "nos vemos", "chao",
            "cerramos", "fin", "salir",
        }
        GO_AHEAD = {
            "hazlo", "adelante", "sigue", "continua", "procede",
            "ejecutalo", "ejecuta", "ya", "listo",
        }
        BARE_YES = {
            "si", "si.", "claro", "dale", "venga", "correcto", "exacto",
            "afirmativo", "por supuesto",
        }
        BARE_NO = {"no", "no.", "nel", "negativo", "cancela", "cancelar"}
        THAT_ONE = {
            "eso mismo", "ese mismo", "esa misma",
            "la primera", "el primero", "primera", "primero",
            "la segunda", "el segundo", "segunda", "segundo",
            "la tercera", "el tercero", "tercera", "tercero",
            "la cuarta", "el cuarto", "cuarta", "cuarto",
            "la primera opcion", "la segunda opcion",
        }

        mapping = {
            "thanks": THANKS,
            "ack_positive": ACK_POSITIVE,
            "pause": PAUSE,
            "bye": BYE,
            "go_ahead": GO_AHEAD,
            "bare_yes": BARE_YES,
            "bare_no": BARE_NO,
            "that_one": THAT_ONE,
        }

        target = mapping.get(kind, set())
        if lowered in target:
            return True
        return any(phrase in lowered for phrase in target if len(phrase) > 4)

    def _is_continuity_phrase_exact(self, lowered: str, kind: str) -> bool:
        """
        Versión estricta: solo devuelve True si el texto completo coincide
        exactamente con una de las frases del conjunto.
        Usada para 'ack_positive' para evitar interceptar frases de acción
        que comiencen por "vale ...", "ok ...", "bien ...", etc.
        """
        ACK_POSITIVE = {
            "genial", "perfecto", "estupendo", "muy bien", "bien", "ok", "okay",
            "de acuerdo", "entendido", "recibido", "vale", "venga vale",
        }
        mapping = {
            "ack_positive": ACK_POSITIVE,
        }
        target = mapping.get(kind, set())
        return lowered in target

    # ─────────────────────────────────────────────
    # detección natural de borrado
    # ─────────────────────────────────────────────
    def _is_natural_delete_request(self, lowered: str) -> bool:
        phrases = [
            "borralo", "bórralo",
            "borrame", "bórrame",
            "borra la carpeta",
            "borrame la carpeta",
            "borra el archivo",
            "borrame el archivo",
            "borra el txt",
            "borrame el txt",
            "eliminalo", "elimínalo",
            "eliminame", "elimíname",
            "elimina la carpeta",
            "eliminame la carpeta",
            "elimina el archivo",
            "eliminame el archivo",
            "elimina el txt",
            "eliminame el txt",
            "borra ese archivo", "elimina ese archivo",
            "borra ese txt", "elimina ese txt",
            "borra esa carpeta", "elimina esa carpeta",
            "borra eso", "elimina eso",
            "quita ese archivo", "quítalo",
            "quita la carpeta",
            "manda a la papelera",
            "mueve a la papelera",
            "envia a la papelera",
            "borrarlo", "eliminarlo",
        ]
        return any(phrase in lowered for phrase in phrases)

    def _try_natural_delete_reference_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)
        entity = self._resolve_referenced_entity(lowered)

        if entity is None:
            return None

        return self._build_delete_preview(
            target_path=entity["path"],
            confidence=0.96,
            entity=entity,
        )

    # ─────────────────────────────────────────────
    # preview + confirmación reforzada de borrado
    # ─────────────────────────────────────────────

    def _build_delete_preview(
        self,
        target_path: str,
        confidence: float,
        entity: Optional[dict[str, Any]] = None,
    ) -> AgentResult:
        path = Path(target_path)

        policy = self._check_safe_target(target_path)
        if policy.decision == "deny":
            return AgentResult(
                message="No puedo preparar ese borrado porque la ruta está fuera de las ubicaciones permitidas.",
                action="delete_file_denied",
                target_path=target_path,
                details={"confidence": confidence},
                policy=policy,
            )

        if not path.exists():
            return AgentResult(
                message=f"No encuentro '{path.name}' para borrarlo.",
                action="delete_file_not_found",
                target_path=target_path,
                details={"confidence": confidence},
                policy=PolicyDecision(decision="allow"),
            )

        confirmation_token = f"confirm_{uuid.uuid4().hex[:12]}"

        preview = {
            "dry_run": True,
            "action": "delete_file",
            "target_path": target_path,
            "file_name": path.name,
            "exists": path.exists(),
            "is_file": path.is_file(),
            "is_dir": path.is_dir(),
        }

        self.memory["pending_clarification"] = "action_confirm_high"
        self.memory["pending_confirmation"] = {
            "action_name": "delete_file",
            "target_path": target_path,
            "preview": preview,
            "confirmation_token": confirmation_token,
        }
        self.memory["pending_data"] = {
            "planned_action": "delete_file",
            "target_path": target_path,
            "preview": preview,
            "risk": {
                "level": "high",
                "reason": "permanent_deletion",
                "requires_confirmation": True,
                "confirmation_mode": "strong",
                "decision": "allow",
            },
            "extra_details": {"entity": entity} if entity else {},
            "confirmation_token": confirmation_token,
        }

        return AgentResult(
            message=(
                f"Vale, quieres borrar '{path.name}'.\n"
                "Riesgo: alto (permanent_deletion). Esta acción no se puede deshacer.\n"
                "Necesito confirmación reforzada.\n"
                "Escribe exactamente 'confirmar' para autorizarlo o 'no' para cancelarlo."
            ),
            action="delete_file_awaiting_strong_confirmation",
            target_path=target_path,
            details={
                "confidence": confidence,
                "preview": preview,
                "risk": {
                    "level": "high",
                    "reason": "permanent_deletion",
                    "requires_confirmation": True,
                    "confirmation_mode": "strong",
                    "decision": "allow",
                },
                "risk_level": "high",
                "requires_confirmation": True,
                "confirmation_mode": "strong",
                "confirmation_token": confirmation_token,
                "status": "awaiting_confirmation",
            },
            policy=PolicyDecision(decision="allow"),
        )

    def _build_group_txt_into_folder_preview(self, parsed) -> AgentResult:
        base_path = Path(parsed.target_path)
        destination_folder_name = parsed.extra.get("destination_folder_name") or parsed.folder_name
        destination_folder = base_path / destination_folder_name

        policy = self._check_safe_target(str(base_path), str(destination_folder))
        if policy.decision == "deny":
            return AgentResult(
                message="No puedo preparar esa organización de txt porque la ruta queda fuera de las ubicaciones permitidas.",
                action="group_txt_into_folder_denied",
                target_path=str(base_path),
                details={"confidence": parsed.confidence},
                policy=policy,
            )

        txt_files = []
        if base_path.exists() and base_path.is_dir():
            try:
                for item in sorted(base_path.iterdir(), key=lambda p: p.name.lower()):
                    if item.is_file() and item.suffix.lower() == ".txt":
                        txt_files.append(item.name)
            except Exception:
                txt_files = []

        preview = {
            "dry_run": True,
            "action": "group_txt_into_folder",
            "target_path": str(base_path),
            "destination_folder": str(destination_folder),
            "destination_folder_name": destination_folder_name,
            "txt_files": txt_files,
            "txt_count": len(txt_files),
            "would_create_destination": not destination_folder.exists(),
        }

        return self._create_preview_with_risk(
            action_name="group_txt_into_folder",
            message=(
                f"Vale, quieres mover {len(txt_files)} archivo(s) .txt a la carpeta "
                f"'{destination_folder_name}'."
            ),
            target_path=str(base_path),
            confidence=parsed.confidence,
            preview=preview,
            extra_details={
                "destination_folder_name": destination_folder_name,
                "extra": {
                    "destination_folder": str(destination_folder),
                    "destination_folder_name": destination_folder_name,
                    "group_kind": "txt",
                },
            },
            policy=policy,
            risk={
                "level": "medium",
                "requires_confirmation": True,
                "confirmation_mode": "simple",
                "reason": "group_txt_files",
                "decision": "allow",
            },
        )

    def _build_group_folders_into_folder_preview(self, parsed) -> AgentResult:
        base_path = Path(parsed.target_path)
        destination_folder_name = parsed.extra.get("destination_folder_name") or parsed.folder_name
        destination_folder = base_path / destination_folder_name

        policy = self._check_safe_target(str(base_path), str(destination_folder))
        if policy.decision == "deny":
            return AgentResult(
                message="No puedo preparar esa organización de carpetas porque la ruta queda fuera de las ubicaciones permitidas.",
                action="group_folders_into_folder_denied",
                target_path=str(base_path),
                details={"confidence": parsed.confidence},
                policy=policy,
            )

        folder_names = []
        if base_path.exists() and base_path.is_dir():
            try:
                for item in sorted(base_path.iterdir(), key=lambda p: p.name.lower()):
                    if item.is_dir() and item.name != destination_folder_name:
                        folder_names.append(item.name)
            except Exception:
                folder_names = []

        preview = {
            "dry_run": True,
            "action": "group_folders_into_folder",
            "target_path": str(base_path),
            "destination_folder": str(destination_folder),
            "destination_folder_name": destination_folder_name,
            "folder_names": folder_names,
            "folder_count": len(folder_names),
            "would_create_destination": not destination_folder.exists(),
        }

        return self._create_preview_with_risk(
            action_name="group_folders_into_folder",
            message=(
                f"Vale, quieres mover {len(folder_names)} carpeta(s) dentro de "
                f"'{destination_folder_name}'."
            ),
            target_path=str(base_path),
            confidence=parsed.confidence,
            preview=preview,
            extra_details={
                "destination_folder_name": destination_folder_name,
                "extra": {
                    "destination_folder": str(destination_folder),
                    "destination_folder_name": destination_folder_name,
                    "group_kind": "folders",
                },
            },
            policy=policy,
            risk={
                "level": "high",
                "requires_confirmation": True,
                "confirmation_mode": "strong",
                "reason": "group_folders",
                "decision": "allow",
            },
        )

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

    def _try_natural_conversation_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)

        if lowered in {"todo bien", "hola que tal"}:
            return AgentResult(
                message=(
                    "Todo bien. Estoy listo para ayudarte.\n\n"
                    "Puedes hablarme de forma natural. Por ejemplo:\n"
                    "- 'mírame el escritorio'\n"
                    "- 'a ver si hay un txt que se llame notas'\n"
                    "- 'revísame documentos'\n"
                    "- 'léeme ese archivo'\n"
                    "- 'muévelo a documentos'\n"
                    "- 'renómbralo como notas_v2.txt'\n"
                    "- 'bórralo'"
                ),
                action="small_talk",
                details={"confidence": 0.99},
            )

        if any(x in lowered for x in ["que me recomiendas", "por donde empiezo", "que hago primero"]):
            return AgentResult(
                message=(
                    "Ahora mismo te recomendaría ir paso a paso.\n\n"
                    "1. Primero comprobar qué entiendes ya de forma natural.\n"
                    "2. Luego reforzar memoria persistente.\n"
                    "3. Después afinar aprendizaje por ejemplos.\n\n"
                    "Si quieres, seguimos directamente con archivos, "
                    "con conversación natural o con mejoras del asistente."
                ),
                action="guide_improvement",
                details={"confidence": 0.96},
            )

        if self._is_natural_listing_request(lowered):
            listing = self._try_direct_listing_request(user_text)
            if listing is not None:
                return listing

        if self._is_natural_read_request(lowered):
            direct_read = self._try_direct_natural_read_request(user_text)
            if direct_read is not None:
                return direct_read

        if self._is_natural_delete_request(lowered):
            delete_result = self._try_natural_delete_reference_request(user_text)
            if delete_result is not None:
                return delete_result

        if self._is_natural_move_request(lowered):
            move_result = self._try_natural_move_reference_request(user_text)
            if move_result is not None:
                return move_result

        if self._is_natural_rename_request(lowered):
            rename_result = self._try_natural_rename_reference_request(user_text)
            if rename_result is not None:
                return rename_result

        if any(
            phrase in lowered
            for phrase in [
                "me ayudas",
                "puedes ayudarme",
                "necesito ayuda",
                "no se como seguir",
                "no se que hacer",
            ]
        ):
            return AgentResult(
                message=(
                    "Sí, claro. Dime qué quieres hacer y te voy guiando.\n\n"
                    "Puedo ayudarte a:\n"
                    "- buscar archivos o carpetas\n"
                    "- leer txt\n"
                    "- crear, mover, renombrar o borrar archivos\n"
                    "- organizar carpetas\n"
                    "- darte comandos o scripts\n"
                    "- mejorar el propio asistente"
                ),
                action="small_talk",
                details={"confidence": 0.97},
            )

        return None

    def _is_natural_listing_request(self, lowered: str) -> bool:
        phrases = [
            "mirame el escritorio",
            "mira el escritorio",
            "revisame el escritorio",
            "revisa el escritorio",
            "echale un ojo al escritorio",
            "a ver que hay en el escritorio",
            "que hay por el escritorio",
            "mirame documentos",
            "mirame descargas",
            "revisame documentos",
            "revisame descargas",
            "muestrame documentos",
            "muestrame descargas",
            "lista documentos",
            "lista descargas",
            "que hay en documentos",
            "que hay en descargas",
            "enseñame el escritorio",
            "ensename el escritorio",
        ]
        return any(phrase in lowered for phrase in phrases)

    def _is_natural_read_request(self, lowered: str) -> bool:
        phrases = [
            "a ver si hay",
            "buscame si hay",
            "mira si hay",
            "revisa si hay",
            "comprueba si hay",
            "lee",
            "leeme",
            "léeme",
            "abre",
            "abreme",
            "ábreme",
            "mirame ese archivo",
            "mira ese archivo",
            "lee ese archivo",
            "lee ese txt",
            "abre ese txt",
            "abre ese archivo",
        ]
        return any(phrase in lowered for phrase in phrases)

    def _is_natural_move_request(self, lowered: str) -> bool:
        phrases = [
            "muevelo",
            "muévelo",
            "moverlo",
            "llevalo",
            "llévalo",
            "ponlo en",
            "dejalo en",
            "déjalo en",
            "mandalo a",
            "mueve ese archivo",
            "mueve ese txt",
            "mueve eso a",
        ]
        return any(phrase in lowered for phrase in phrases)

    def _is_natural_rename_request(self, lowered: str) -> bool:
        phrases = [
            "renombralo",
            "renómbralo",
            "cambiale el nombre",
            "cámbiale el nombre",
            "llamalo",
            "llámalo",
            "ponle de nombre",
            "renombra ese archivo",
            "renombra ese txt",
        ]
        return any(phrase in lowered for phrase in phrases)

    def _try_direct_natural_read_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)
        file_name = self.parser._extract_file_name(user_text)
        base = self._extract_base_from_any_text(lowered)

        if not file_name and "txt" in lowered:
            guessed = self._extract_possible_txt_name(lowered)
            if guessed:
                file_name = guessed

        if file_name and base:
            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = str(BASE_PATHS[base] / file_name)
            parsed_like.confidence = 0.94
            return self._handle_read_text_file(parsed_like)

        if file_name and not base:
            self.memory["pending_clarification"] = "read_text_file_location"
            self.memory["pending_data"] = {"file_name": file_name}
            return AgentResult(
                message=(
                    f"Creo que quieres que busque '{file_name}'. "
                    "Dime si lo miro en Escritorio, Documentos o Descargas."
                ),
                action="clarify_read_text_file_location",
                details={
                    "confidence": 0.93,
                    "clarification": {
                        "kind": "read_text_file_location",
                        "message": (
                            f"Creo que quieres que busque '{file_name}'. "
                            "Dime si lo miro en Escritorio, Documentos o Descargas."
                        ),
                    },
                },
            )

        return None

    def _try_natural_move_reference_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)
        entity = self._resolve_referenced_entity(lowered)

        if entity is None:
            return None

        if entity["kind"] != "file":
            return AgentResult(
                message=(
                    "Ahora mismo esa referencia apunta a una carpeta. "
                    "Si quieres mover un archivo, primero necesito que el archivo quede claro."
                ),
                action="clarify_reference_move_target",
                target_path=entity.get("path"),
                details={"confidence": 0.94, "entity": entity},
            )

        destination_base = self._extract_destination_base_simple(lowered)
        if not destination_base:
            if "ahi" in lowered or "ahí" in user_text.lower():
                last_location = self.memory.get("semantic_memory", {}).get("last_location")
                if last_location:
                    destination_path = str(Path(last_location) / Path(entity["path"]).name)
                else:
                    return AgentResult(
                        message=(
                            "Puedo moverlo, pero 'ahí' todavía no está claro. "
                            "Dime por ejemplo: Escritorio, Documentos o Descargas."
                        ),
                        action="clarify_reference_move_destination",
                        target_path=entity["path"],
                        details={"confidence": 0.94, "entity": entity},
                    )
            else:
                return None
        else:
            destination_path = str(BASE_PATHS[destination_base] / Path(entity["path"]).name)

        preview = {
            "dry_run": True,
            "action": "move_file",
            "target_path": entity["path"],
            "destination_path": destination_path,
        }

        parsed_like = type("ParsedLike", (), {})()
        parsed_like.target_path = entity["path"]
        parsed_like.confidence = 0.96
        parsed_like.extra = {"destination_path": destination_path}

        return self._build_risk_managed_preview(
            parsed=parsed_like,
            action_name="move_file",
            message=(
                f"Vale, quieres mover '{Path(entity['path']).name}' a "
                f"'{Path(destination_path).parent.name}'."
            ),
            preview=preview,
            extra_details={
                "extra": parsed_like.extra,
                "entity": entity,
            },
        )

    def _try_natural_rename_reference_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)
        entity = self._resolve_referenced_entity(lowered)

        if entity is None:
            return None

        if entity["kind"] != "file":
            return AgentResult(
                message=(
                    "Ahora mismo esa referencia apunta a una carpeta. "
                    "Si quieres renombrar un archivo, primero necesito que el archivo quede claro."
                ),
                action="clarify_reference_rename_target",
                target_path=entity.get("path"),
                details={"confidence": 0.94, "entity": entity},
            )

        new_name = self._extract_new_name_from_text(user_text)
        if not new_name:
            new_name = self._extract_new_name_natural(user_text)

        if not new_name:
            return AgentResult(
                message=(
                    "Puedo renombrarlo, pero necesito el nombre nuevo. "
                    "Por ejemplo: 'renómbralo a notas_v2.txt'."
                ),
                action="clarify_reference_rename_name",
                target_path=entity["path"],
                details={"confidence": 0.94, "entity": entity},
            )

        preview = {
            "dry_run": True,
            "action": "rename_file",
            "target_path": entity["path"],
            "destination_path": str(Path(entity["path"]).with_name(new_name)),
        }

        parsed_like = type("ParsedLike", (), {})()
        parsed_like.target_path = entity["path"]
        parsed_like.confidence = 0.96
        parsed_like.new_name = new_name
        parsed_like.extra = {"destination_path": str(Path(entity["path"]).with_name(new_name))}

        return self._build_risk_managed_preview(
            parsed=parsed_like,
            action_name="rename_file",
            message=f"Vale, quieres renombrar '{Path(entity['path']).name}' a '{new_name}'.",
            preview=preview,
            extra_details={
                "new_name": new_name,
                "extra": parsed_like.extra,
                "entity": entity,
            },
        )

    def _extract_new_name_natural(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:llamalo|llámalo)\s+([^\n]+)$",
            r"(?:ponle de nombre)\s+([^\n]+)$",
            r"(?:renombra(?:\s+ese\s+(?:archivo|txt))?\s+a)\s+([^\n]+)$",
            r"(?:renombra(?:\s+ese\s+(?:archivo|txt))?\s+como)\s+([^\n]+)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, text.strip(), re.IGNORECASE)
            if match:
                value = match.group(1).strip().strip('"').strip("'").strip()
                if value:
                    return value

        return None

    def _extract_possible_txt_name(self, lowered: str) -> Optional[str]:
        patterns = [
            r"txt\s+que\s+se\s+llame\s+([a-zA-Z0-9_\-\.]+)",
            r"archivo\s+que\s+se\s+llame\s+([a-zA-Z0-9_\-\.]+)",
            r"se\s+llame\s+([a-zA-Z0-9_\-\.]+)",
            r"llamado\s+([a-zA-Z0-9_\-\.]+)",
            r"llamada\s+([a-zA-Z0-9_\-\.]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                value = match.group(1).strip().strip(".")
                if value:
                    if not value.lower().endswith(".txt"):
                        value += ".txt"
                    return value
        return None

    def _handle_soft_unknown(self, user_text: str, confidence: float) -> AgentResult:
        lowered = self._normalize_text(user_text)

        if any(x in lowered for x in ["guiame", "ayudame", "como sigo"]):
            return self._handle_guide_improvement()

        if any(x in lowered for x in [
            "script", "comando", "powershell", "docker", "git", "python", "fastapi",
        ]):
            return AgentResult(
                message=(
                    "Creo que quieres ayuda técnica local.\n\n"
                    "Puedo darte comandos, scripts y guías rápidas para PowerShell, "
                    "Git, Docker, Python/FastAPI, React, PHP o MySQL.\n"
                    "Dímelo de forma directa, por ejemplo:\n"
                    "- 'dame comandos de git'\n"
                    "- 'necesito un script powershell'\n"
                    "- 'genera código para mejorar la conversación natural'"
                ),
                action="local_dev_help",
                details={"confidence": max(confidence, 0.7)},
            )

        if any(x in lowered for x in [
            "archivo", "carpeta", "txt", "escritorio", "documentos", "descargas",
        ]):
            return AgentResult(
                message=(
                    "No lo he pillado del todo, pero creo que estás intentando hacer "
                    "algo con archivos o carpetas.\n\n"
                    "Prueba de una de estas formas:\n"
                    "- 'mirame el escritorio'\n"
                    "- 'lista solo los txt de documentos'\n"
                    "- 'léeme notas.txt del escritorio'\n"
                    "- 'crea una carpeta llamada pruebas en documentos'\n"
                    "- 'renómbralo a notas_v2.txt'\n"
                    "- 'bórralo'"
                ),
                action="unknown",
                details={"confidence": confidence},
            )

        return AgentResult(
            message=self._friendly_unknown_message(),
            action="unknown",
            details={"confidence": confidence},
        )

    def _try_direct_guidance_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = user_text.lower().strip()

        direct_guide_phrases = {
            "guiame", "guíame", "guia", "guía",
            "ayudame", "ayúdame",
            "orientame", "oriéntame",
            "por donde sigo",
            "qué hago ahora", "que hago ahora",
            "como sigo", "cómo sigo",
        }

        if lowered not in direct_guide_phrases and not any(
            phrase in lowered
            for phrase in [
                "guíame", "guiame", "ayúdame", "ayudame",
                "oriéntame", "orientame",
                "por donde sigo",
                "qué hago ahora", "que hago ahora",
                "cómo sigo", "como sigo",
            ]
        ):
            return None

        pending_improvement = self.memory.get("pending_improvement")
        if pending_improvement and pending_improvement.get("title"):
            return self._handle_guide_improvement()

        default_improvement = {
            "title": "Mejorar conversación natural y ayuda contextual",
            "status": "suggested",
        }
        self.memory["pending_improvement"] = default_improvement

        return AgentResult(
            message=(
                "Perfecto. Te guío.\n\n"
                "Ahora mismo te recomiendo este orden:\n"
                "1. Mejorar frases directas como 'guíame', 'ayúdame' o 'cómo sigo'.\n"
                "2. Reforzar memoria conversacional por entidades y palabras clave.\n"
                "3. Añadir ayuda local para desarrollo y scripts.\n"
                "4. Permitir generación limitada de código de auto-mejora.\n\n"
                "Lo siguiente más útil sería reforzar primero la conversación natural.\n"
                "Puedes decirme 'propónme cambios' o pedirme directamente el código."
            ),
            action="guide_improvement",
            details={
                "confidence": 0.99,
                "guided_improvement": {
                    "selected_improvement": "Mejorar conversación natural y ayuda contextual",
                    "steps": [
                        "mejorar frases directas",
                        "reforzar memoria conversacional",
                        "añadir ayuda local de desarrollo",
                        "permitir generación limitada de código",
                    ],
                },
            },
        )

    def _try_conversation_bookmark_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = user_text.lower().strip()

        save_patterns = [
            r"(?:recuerda|guarda|memoriza)\s+(?:esta\s+conversaci[oó]n|esto|este\s+estado)\s+(?:como|con)\s+([a-zA-Z0-9_\-]+)",
            r"(?:llama|pon)\s+(?:a\s+)?(?:esta\s+conversaci[oó]n|este\s+estado)\s+([a-zA-Z0-9_\-]+)",
        ]

        recall_patterns = [
            r"(?:recuerda|carga|recupera|usa)\s+([a-zA-Z0-9_\-]+)",
            r"(?:quiero\s+recordar|quiero\s+recuperar)\s+([a-zA-Z0-9_\-]+)",
        ]

        for pattern in save_patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                keyword = match.group(1).strip()
                snapshot = {
                    "recent_history": list(self.memory.get("recent_history", [])),
                    "semantic_memory": dict(self.memory.get("semantic_memory", {})),
                    "pending_improvement": self.memory.get("pending_improvement"),
                    "generated_help": self.memory.get("generated_help"),
                    "generated_code": self.memory.get("generated_code"),
                    "last_user_code": self.memory.get("last_user_code"),
                    "learned_code_patterns": list(self.memory.get("learned_code_patterns", [])),
                }
                self.memory["conversation_bookmarks"][keyword] = snapshot

                return AgentResult(
                    message=f"Perfecto. He guardado este contexto con la palabra clave '{keyword}'.",
                    action="conversation_bookmark_saved",
                    details={
                        "confidence": 0.99,
                        "bookmark_keyword": keyword,
                    },
                )

        for pattern in recall_patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                keyword = match.group(1).strip()
                saved = self.memory.get("conversation_bookmarks", {}).get(keyword)

                if not saved:
                    return AgentResult(
                        message=f"No tengo ningún contexto guardado con la palabra clave '{keyword}'.",
                        action="conversation_bookmark_missing",
                        details={
                            "confidence": 0.95,
                            "bookmark_keyword": keyword,
                        },
                    )

                self.memory["recent_history"] = saved.get("recent_history", [])
                self.memory["semantic_memory"] = saved.get("semantic_memory", {})
                self.memory["pending_improvement"] = saved.get("pending_improvement")
                self.memory["generated_help"] = saved.get("generated_help")
                self.memory["generated_code"] = saved.get("generated_code")
                self.memory["last_user_code"] = saved.get("last_user_code")
                self.memory["learned_code_patterns"] = saved.get("learned_code_patterns", [])

                return AgentResult(
                    message=(
                        f"He recuperado el contexto guardado como '{keyword}'.\n\n"
                        "Ya puedo seguir desde ese estado dentro de esta sesión."
                    ),
                    action="conversation_bookmark_loaded",
                    details={
                        "confidence": 0.99,
                        "bookmark_keyword": keyword,
                    },
                )

        return None


    def _try_local_dev_help_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)

        generation_triggers = [
            "genera codigo", "genera código", "dame codigo", "dame código",
            "proponme codigo", "proponme código", "crea un script",
            "genera un script", "hazme un script", "dame un script",
            "creame un script", "script bash", "script powershell",
            "script python", "script cmd", "script bat", "archivo .bat",
        ]
        if any(trigger in lowered for trigger in generation_triggers):
            return None

        dev_triggers = [
            "comando", "command", "terminal", "python", "fastapi",
            "docker", "docker compose", "git", "nginx", "react",
            "php", "mysql", "ayudame con desarrollo",
            "ayúdame con desarrollo", "dame comandos",
        ]
        if not any(trigger in lowered for trigger in dev_triggers):
            return None

        help_blocks = []

        if "powershell" in lowered or "cmd" in lowered or "terminal" in lowered:
            help_blocks.append(
                "Comandos útiles de sistema:\n"
                "- Entrar al escritorio: `cd $HOME\\Desktop`\n"
                "- Listar contenido: `dir`\n"
                "- Crear carpeta: `mkdir NombreCarpeta`\n"
                "- Crear txt: `echo hola > nota.txt`\n"
            )
        if "git" in lowered:
            help_blocks.append(
                "Comandos útiles de Git:\n"
                "- Iniciar repo: `git init`\n"
                "- Ver estado: `git status`\n"
                "- Añadir cambios: `git add .`\n"
                '- Commit: `git commit -m "mensaje"`\n'
            )
        if "docker" in lowered:
            help_blocks.append(
                "Comandos útiles de Docker:\n"
                "- Levantar compose: `docker compose up -d`\n"
                "- Ver contenedores: `docker ps`\n"
                "- Ver logs: `docker compose logs -f`\n"
                "- Parar servicios: `docker compose down`\n"
            )
        if "python" in lowered or "fastapi" in lowered:
            help_blocks.append(
                "Comandos útiles de Python/FastAPI:\n"
                "- Crear venv: `python -m venv .venv`\n"
                "- Activar en PowerShell: `.\\.venv\\Scripts\\Activate.ps1`\n"
                "- Instalar dependencias: `pip install -r requirements.txt`\n"
                "- Lanzar FastAPI: `uvicorn main:app --reload`\n"
            )
        if "react" in lowered:
            help_blocks.append(
                "Comandos útiles de React:\n"
                "- Crear proyecto Vite: `npm create vite@latest`\n"
                "- Instalar deps: `npm install`\n"
                "- Lanzar dev: `npm run dev`\n"
                "- Build: `npm run build`\n"
            )
        if "php" in lowered or "mysql" in lowered:
            help_blocks.append(
                "Comandos útiles de PHP/MySQL:\n"
                "- Servidor PHP: `php -S localhost:8000`\n"
                "- Entrar a MySQL: `mysql -u root -p`\n"
                "- Importar SQL: `mysql -u root -p basedatos < dump.sql`\n"
            )
        if not help_blocks:
            help_blocks.append(
                "Puedo ayudarte con desarrollo local, scripts y comandos.\n"
                "Por ejemplo: PowerShell, Git, Docker, Python/FastAPI, React, PHP o MySQL."
            )

        message = "\n".join(help_blocks)
        self.memory["generated_help"] = {
            "topic": "local_dev_help",
            "content": message,
        }
        return AgentResult(
            message=message,
            action="local_dev_help",
            details={"confidence": 0.98, "help_topic": "local_dev_help"},
        )

    def _try_generate_code_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)

        generation_triggers = [
            "genera codigo", "genera código", "dame codigo", "dame código",
            "proponme codigo", "proponme código", "crea un script",
            "genera un script", "hazme un script", "dame un script",
            "creame un script", "créame un script", "script bash",
            "script powershell", "script python", "script cmd",
            "script bat", "archivo .bat", "hazme codigo", "hazme código",
        ]
        if not any(x in lowered for x in generation_triggers):
            return None

        language = self._detect_code_language(lowered)
        topic = self._detect_code_topic(lowered)
        detail_level = self._detect_code_detail_level(lowered)

        code, summary = self._build_generated_code(
            language=language,
            topic=topic,
            detail_level=detail_level,
            user_text=user_text,
            lowered=lowered,
        )

        self.memory["generated_code"] = {
            "topic": topic,
            "language": language,
            "detail_level": detail_level,
            "code": code,
            "summary": summary,
            "source_user_text": user_text,
        }

        return AgentResult(
            message=(
                f"Te dejo este ejemplo en {language}:\n\n"
                f"{code}\n\n"
                f"Resumen: {summary}\n\n"
                "Ahora puedes pedirme cosas como:\n"
                "- 'explícamelo'\n"
                "- 'explícalo paso a paso'\n"
                "- 'explícalo línea por línea'\n"
                "- 'hazlo más fácil'\n"
                "- 'hazme uno más completo'"
            ),
            action="generated_code_help",
            details={
                "confidence": 0.98,
                "code_topic": topic,
                "language": language,
                "detail_level": detail_level,
                "code": code,
                "summary": summary,
            },
        )

    def _try_explain_user_code_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)

        triggers = [
            "explicame este codigo",
            "explicame este código",
            "explica este codigo",
            "explica este código",
            "que hace este codigo",
            "qué hace este código",
            "revisa este codigo",
            "revisa este código",
            "analiza este codigo",
            "analiza este código",
            "te paso un codigo",
            "te paso un código",
            "aprende de este codigo",
            "aprende de este código",
            "recuerda este codigo",
            "recuerda este código",
        ]

        if not any(trigger in lowered for trigger in triggers):
            return None

        code = self._extract_code_block_from_text(user_text)
        if not code:
            return AgentResult(
                message=(
                    "Pásame el código justo después del mensaje.\n\n"
                    "Ejemplo:\n"
                    "explicame este codigo:\n\n"
                    "from pathlib import Path\n"
                    "base = Path('Pruebas')\n"
                    "base.mkdir(exist_ok=True)"
                ),
                action="explain_user_code_missing",
                details={"confidence": 0.95},
            )

        language = self._detect_code_language_from_code(code)
        explanation = self._build_user_code_explanation(code, language)
        learned_pattern = self._build_learned_code_pattern(code, language)

        learned = self.memory.get("learned_code_patterns", [])
        similar_pattern = self._find_similar_learned_pattern(
            language=language,
            task_type=learned_pattern.get("task_type"),
            concepts=learned_pattern.get("concepts", []),
        )

        self.memory["last_user_code"] = {
            "language": language,
            "code": code,
            "summary": learned_pattern["summary"],
            "concepts": learned_pattern["concepts"],
        }

        learned.append(learned_pattern)
        self.memory["learned_code_patterns"] = learned[-20:]

        message = explanation
        if similar_pattern and similar_pattern.get("code") != code:
            message += (
                "\n\nEsto se parece a un patrón que ya tengo aprendido:\n"
                f"- {similar_pattern['summary']}"
            )

        return AgentResult(
            message=message,
            action="explain_user_code",
            details={
                "confidence": 0.98,
                "language": language,
                "summary": learned_pattern["summary"],
                "concepts": learned_pattern["concepts"],
                "task_type": learned_pattern.get("task_type"),
                "difficulty": learned_pattern.get("difficulty"),
            },
        )

    def _extract_code_block_from_text(self, user_text: str) -> Optional[str]:
        if "```" in user_text:
            parts = user_text.split("```")
            if len(parts) >= 3:
                block = parts[1]
                block_lines = block.splitlines()
                if block_lines and len(block_lines[0].strip()) < 20 and re.fullmatch(r"[A-Za-z0-9_+\-]*", block_lines[0].strip()):
                    block = "\n".join(block_lines[1:])
                block = block.strip()
                if block:
                    return block

        separators = ["codigo:", "código:", "script:", "bloque:"]
        lowered = self._normalize_text(user_text)
        for sep in separators:
            sep_norm = self._normalize_text(sep)
            idx = lowered.find(sep_norm)
            if idx != -1:
                raw_tail = user_text[idx + len(sep):].strip()
                if raw_tail:
                    return raw_tail

        lines = user_text.splitlines()
        if len(lines) >= 2:
            tail = "\n".join(lines[1:]).strip()
            if tail and any(tok in tail for tok in ["=", "def ", "class ", "import ", "echo ", "mkdir", "Get-ChildItem", "{", "}", "Path(", "print("]):
                return tail

        return None

    def _detect_code_language_from_code(self, code: str) -> str:
        lowered = code.lower()
        if any(token in lowered for token in ["get-childitem", "new-item", "set-content", "$folder", "write-host"]):
            return "powershell"
        if any(token in lowered for token in ["@echo off", "pause", "%~dp0"]):
            return "batch"
        if any(token in lowered for token in ["#!/usr/bin/env bash", "find .", "ls -la", "mkdir -p", "set -e"]):
            return "bash"
        if any(token in lowered for token in ["from pathlib import", "print(", "def ", "class ", "import ", "path("]):
            return "python"
        return "unknown"

    def _try_explain_generated_code_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)

        explain_triggers = [
            "explicame el codigo", "explícame el código",
            "explicame lo que has generado", "explícame lo que has generado",
            "explica el codigo", "explica el código",
            "explica lo que has generado",
            "no entiendo el codigo", "no entiendo el código",
            "que hace ese codigo", "qué hace ese código",
            "que hace este codigo", "qué hace este código",
            "desglosalo", "desglósalo",
            "explicamelo", "explícamelo",
            "paso a paso", "linea por linea", "línea por línea",
            "hazlo mas facil", "hazlo más fácil",
        ]
        if not any(trigger in lowered for trigger in explain_triggers):
            return None

        stored = self.memory.get("generated_code")
        source_kind = "generated_code"
        if not stored or not stored.get("code"):
            stored = self.memory.get("last_user_code")
            source_kind = "user_code"

        if not stored or not stored.get("code"):
            return AgentResult(
                message=(
                    "Ahora mismo no tengo ningún código reciente guardado para explicarte.\n"
                    "Primero pídeme algo como:\n"
                    "- 'dame un script python'\n"
                    "- 'genera un script bash'\n"
                    "- 'explicame este codigo:' seguido del bloque"
                ),
                action="explain_generated_code_missing",
                details={"confidence": 0.95},
            )

        code = stored.get("code", "")
        topic = stored.get("topic", "codigo")
        language = stored.get("language", "texto")

        mode = "normal"
        if "linea por linea" in lowered or "línea por línea" in lowered:
            mode = "line_by_line"
        elif "paso a paso" in lowered:
            mode = "step_by_step"
        elif "mas facil" in lowered or "más fácil" in lowered or "no entiendo" in lowered:
            mode = "easy"

        explanation = self._build_code_explanation(code=code, language=language, topic=topic, mode=mode)
        self.memory["generated_help"] = {
            "topic": "generated_code_explanation",
            "content": explanation,
        }
        return AgentResult(
            message=explanation,
            action="explain_generated_code",
            details={
                "confidence": 0.98,
                "code_topic": topic,
                "language": language,
                "explanation_mode": mode,
                "source_kind": source_kind,
            },
        )

    def _build_code_explanation(self, code: str, language: str, topic: str, mode: str = "normal") -> str:
        lines = [line for line in code.splitlines() if line.strip()]
        intro = (
            f"Te explico el último código guardado.\n"
            f"Lenguaje: {language}\n"
            f"Tema: {topic}\n"
        )

        if mode == "easy":
            return (
                f"{intro}\n"
                "Explicación sencilla:\n"
                "- Este código es un ejemplo base.\n"
                "- Su objetivo es automatizar una tarea pequeña.\n"
                "- Primero prepara el entorno o la carpeta de trabajo.\n"
                "- Después crea, mueve o modifica algo.\n"
                "- Al final muestra el resultado para comprobar que ha funcionado.\n\n"
                "En resumen: prepara algo, hace la acción principal y luego enseña el resultado.\n\n"
                "Código recordado:\n"
                f"{code}"
            )

        if mode == "step_by_step":
            steps = [f"{idx}. `{line}`" for idx, line in enumerate(lines, start=1)]
            return (
                f"{intro}\n"
                "Explicación paso a paso:\n"
                + "\n".join(steps)
                + "\n\nSi quieres, ahora te lo puedo explicar línea por línea."
            )

        if mode == "line_by_line":
            explained_lines = []
            for idx, line in enumerate(lines, start=1):
                line_lower = line.lower()
                if "mkdir" in line_lower or "new-item" in line_lower or "mkdir -p" in line_lower:
                    desc = "Aquí se crea la carpeta de trabajo si no existe."
                elif "write_text" in line_lower or "set-content" in line_lower or "echo " in line_lower:
                    desc = "Aquí se escribe contenido dentro de un archivo."
                elif "print(" in line_lower or "get-childitem" in line_lower or "ls -la" in line_lower or "dir " in line_lower:
                    desc = "Aquí se muestra el resultado por pantalla."
                elif "from pathlib import path" in line_lower or "import " in line_lower:
                    desc = "Aquí se importa una herramienta para trabajar con rutas o ejecutar tareas."
                elif "set -e" in line_lower:
                    desc = "Esto hace que el script se detenga si ocurre un error."
                else:
                    desc = "Esta línea forma parte de la lógica del script."
                explained_lines.append(f"{idx}. `{line}` → {desc}")

            return (
                f"{intro}\n"
                "Explicación línea por línea:\n"
                + "\n".join(explained_lines)
                + "\n\nSi quieres, te lo reformulo todavía más simple."
            )

        return (
            f"{intro}\n"
            "Resumen general:\n"
            "- Es un ejemplo base pensado para ayudarte con una automatización pequeña.\n"
            "- Normalmente prepara una carpeta o ruta.\n"
            "- Luego crea, escribe o modifica algún archivo.\n"
            "- Finalmente enseña el resultado para verificarlo.\n\n"
            "Qué hace este bloque en pocas palabras:\n"
            "- prepara\n"
            "- ejecuta\n"
            "- comprueba\n\n"
            "Si quieres, puedo explicártelo paso a paso o línea por línea.\n\n"
            f"Código recordado:\n{code}"
        )

    def _build_user_code_explanation(self, code: str, language: str) -> str:
        lines = [line for line in code.splitlines() if line.strip()]

        explanation_lines = []
        for idx, line in enumerate(lines, start=1):
            line_lower = line.lower()

            if "from pathlib import" in line_lower:
                desc = "Importa una herramienta para trabajar con rutas y archivos."
            elif "mkdir" in line_lower or "new-item" in line_lower:
                desc = "Crea una carpeta si no existe."
            elif "write_text" in line_lower or "set-content" in line_lower or "echo " in line_lower:
                desc = "Escribe contenido dentro de un archivo."
            elif "print(" in line_lower or "get-childitem" in line_lower or "ls " in line_lower or line_lower.startswith("dir "):
                desc = "Muestra el resultado por pantalla."
            elif "=" in line:
                desc = "Guarda un valor en una variable."
            else:
                desc = "Forma parte de la lógica general del código."

            explanation_lines.append(f"{idx}. `{line}` → {desc}")

        return (
            f"He detectado que probablemente es código {language}.\n\n"
            "Resumen:\n"
            "- Este bloque parece orientado a automatizar una tarea sencilla.\n"
            "- Crea o prepara recursos, ejecuta una acción y luego muestra o deja el resultado.\n\n"
            "Explicación línea por línea:\n"
            + "\n".join(explanation_lines)
        )

    def _build_learned_code_pattern(self, code: str, language: str) -> dict[str, Any]:
        lowered = code.lower()
        concepts: list[str] = []
        task_type = "unknown"
        difficulty = "basic"

        if "pathlib" in lowered:
            concepts.append("pathlib")
        if "shutil" in lowered:
            concepts.append("shutil")
        if "subprocess" in lowered:
            concepts.append("subprocess")
        if "uvicorn" in lowered:
            concepts.append("uvicorn")
        if "get-childitem" in lowered:
            concepts.append("get-childitem")
        if "set-content" in lowered:
            concepts.append("set-content")
        if "write_text" in lowered:
            concepts.append("write_text")
        if "mkdir" in lowered or "new-item" in lowered or "mkdir -p" in lowered:
            concepts.append("crear carpeta")
        if "rename(" in lowered or ".with_name(" in lowered:
            concepts.append("renombrar archivo")
        if "move(" in lowered or "shutil.move" in lowered or " mv " in lowered:
            concepts.append("mover archivo")
        if "print(" in lowered or "write-host" in lowered or "echo " in lowered or "dir " in lowered or "ls " in lowered:
            concepts.append("mostrar resultado")
        if "rglob(" in lowered or "find ." in lowered or "-recurse" in lowered:
            concepts.append("buscar archivos")
        if "write_text" in lowered or "set-content" in lowered or "echo " in lowered:
            concepts.append("escribir archivo")

        if "uvicorn" in lowered or "fastapi" in lowered:
            task_type = "run_backend"
        elif "rglob(" in lowered or "find ." in lowered or "-recurse" in lowered:
            task_type = "find_files"
        elif "shutil.move" in lowered or " mv " in lowered:
            task_type = "move_files"
        elif "rename(" in lowered or ".with_name(" in lowered:
            task_type = "rename_files"
        elif (
            ("mkdir" in lowered or "new-item" in lowered or "mkdir -p" in lowered)
            and ("write_text" in lowered or "set-content" in lowered or "echo " in lowered)
        ):
            task_type = "create_folder_and_write_file"
        elif "mkdir" in lowered or "new-item" in lowered or "mkdir -p" in lowered:
            task_type = "create_folder"
        elif "write_text" in lowered or "set-content" in lowered:
            task_type = "write_file"

        if any(x in lowered for x in ["try:", "except", "subprocess", "shutil", "def ", "class "]):
            difficulty = "intermediate"

        summary_map = {
            "run_backend": "Código para lanzar un backend o servicio.",
            "find_files": "Código para buscar o listar archivos.",
            "move_files": "Código para mover archivos.",
            "rename_files": "Código para renombrar archivos.",
            "create_folder_and_write_file": "Código que crea una carpeta y escribe un archivo.",
            "create_folder": "Código para crear una carpeta.",
            "write_file": "Código para escribir un archivo.",
            "unknown": "Bloque de código aprendido desde entrada del usuario.",
        }

        summary = summary_map.get(task_type, "Bloque de código aprendido desde entrada del usuario.")

        return {
            "language": language,
            "task_type": task_type,
            "difficulty": difficulty,
            "code": code,
            "summary": summary,
            "concepts": sorted(set(concepts)),
            "source": "user_code",
        }

    def _find_similar_learned_pattern(
        self,
        language: Optional[str] = None,
        task_type: Optional[str] = None,
        concepts: Optional[list[str]] = None,
    ) -> Optional[dict[str, Any]]:
        patterns = self.memory.get("learned_code_patterns", [])
        if not patterns:
            return None

        concepts = concepts or []
        best_pattern = None
        best_score = -1

        for pattern in patterns:
            score = 0

            if language and pattern.get("language") == language:
                score += 3

            if task_type and pattern.get("task_type") == task_type:
                score += 4

            learned_concepts = set(pattern.get("concepts", []))
            shared = learned_concepts.intersection(concepts)
            score += len(shared)

            if score > best_score:
                best_score = score
                best_pattern = pattern

        if best_score <= 0:
            return None

        return best_pattern

    def _infer_user_code_purpose(self, code: str) -> str:
        lowered = code.lower()
        if "uvicorn" in lowered or "fastapi" in lowered:
            return "arrancar backend fastapi"
        if any(token in lowered for token in ["write_text", "set-content", "echo "]):
            return "crear o escribir archivos"
        if any(token in lowered for token in ["mkdir", "new-item", "mkdir -p"]):
            return "crear carpetas"
        if any(token in lowered for token in ["rglob(", "find .", "get-childitem", "-filter *.txt"]):
            return "buscar o listar archivos"
        if any(token in lowered for token in ["rename", ".with_name"]):
            return "renombrar archivos"
        if any(token in lowered for token in ["shutil.move", "mv ", "move-item"]):
            return "mover archivos"
        return "automatización general"

    def _extract_code_concepts(self, code: str) -> list[str]:
        lowered = code.lower()
        concepts: list[str] = []
        mapping = {
            "pathlib": ["from pathlib import", "path("],
            "mkdir": ["mkdir", "new-item", "mkdir -p"],
            "write_text": ["write_text", "set-content", "echo "],
            "listing": ["rglob(", "find .", "get-childitem", "dir ", "ls -la"],
            "rename": ["rename", ".with_name"],
            "move": ["shutil.move", "mv ", "move-item"],
            "fastapi": ["uvicorn", "fastapi"],
            "venv": ["venv"],
        }
        for concept, tokens in mapping.items():
            if any(token in lowered for token in tokens):
                concepts.append(concept)
        return concepts

    def _try_conversational_memory_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = user_text.lower().strip()
        mem = self.memory.get("semantic_memory", {})

        memory_triggers = [
            "recuerdas", "te acuerdas",
            "cuál fue", "cual fue",
            "qué fue lo último", "que fue lo ultimo",
            "qué carpeta", "que carpeta",
            "qué archivo", "que archivo",
            "qué txt", "que txt",
            "dónde miraste", "donde miraste",
            "qué miraste", "que miraste",
            "qué leíste", "que leiste",
            "qué creaste", "que creaste",
            "última carpeta", "ultima carpeta",
            "último archivo", "ultimo archivo",
        ]

        if not any(trigger in lowered for trigger in memory_triggers):
            return None

        if any(x in lowered for x in [
            "carpeta creada", "última carpeta creada", "ultima carpeta creada",
            "qué carpeta creaste", "que carpeta creaste",
            "recuerdas la carpeta creada",
        ]):
            folder = mem.get("last_created_folder") or mem.get("last_folder")
            if folder:
                status_text = ""
                if folder.get("status") == "prepared":
                    status_text = (
                        " La tengo registrada como carpeta preparada o prevista en la conversación."
                    )
                return AgentResult(
                    message=(
                        f"Sí. La última carpeta que tengo en memoria es '{folder['name']}'."
                        + (f" Estaba en '{folder['parent']}'." if folder.get("parent") else "")
                        + status_text
                    ),
                    action="memory_answer",
                    details={
                        "confidence": 0.99,
                        "memory_topic": "last_created_folder",
                        "memory_value": folder,
                    },
                )

            return AgentResult(
                message="Ahora mismo no tengo ninguna carpeta creada reciente guardada en memoria.",
                action="memory_answer",
                details={
                    "confidence": 0.95,
                    "memory_topic": "last_created_folder",
                    "memory_value": None,
                },
            )

        if any(x in lowered for x in [
            "última carpeta", "ultima carpeta",
            "recuerdas la carpeta", "te acuerdas de la carpeta",
        ]):
            folder = mem.get("last_folder")
            if folder:
                return AgentResult(
                    message=(
                        f"Sí. La última carpeta relevante fue '{folder['name']}'."
                        + (f" Dentro de '{folder['parent']}'." if folder.get("parent") else "")
                    ),
                    action="memory_answer",
                    details={
                        "confidence": 0.99,
                        "memory_topic": "last_folder",
                        "memory_value": folder,
                    },
                )

            return AgentResult(
                message="No tengo una carpeta reciente clara en memoria ahora mismo.",
                action="memory_answer",
                details={
                    "confidence": 0.95,
                    "memory_topic": "last_folder",
                    "memory_value": None,
                },
            )

        if any(x in lowered for x in [
            "qué txt leíste", "que txt leiste",
            "qué archivo leíste", "que archivo leiste",
            "último txt", "ultimo txt",
            "último archivo", "ultimo archivo",
            "recuerdas el txt", "recuerdas el archivo",
        ]):
            file_info = mem.get("last_read_file") or mem.get("last_file")
            if file_info:
                return AgentResult(
                    message=(
                        f"Sí. El último archivo que recuerdo es '{file_info['name']}'."
                        + (f" Estaba en '{file_info['parent']}'." if file_info.get("parent") else "")
                    ),
                    action="memory_answer",
                    details={
                        "confidence": 0.99,
                        "memory_topic": "last_file",
                        "memory_value": file_info,
                    },
                )

            return AgentResult(
                message="No tengo ningún archivo reciente guardado en memoria.",
                action="memory_answer",
                details={
                    "confidence": 0.95,
                    "memory_topic": "last_file",
                    "memory_value": None,
                },
            )

        if any(x in lowered for x in [
            "dónde miraste", "donde miraste",
            "qué carpeta revisaste", "que carpeta revisaste",
            "qué ubicación miraste", "que ubicacion miraste",
            "última ubicación", "ultima ubicacion",
        ]):
            location = mem.get("last_listed_location") or mem.get("last_location")
            if location:
                return AgentResult(
                    message=f"La última ubicación que recuerdo haber revisado es '{location}'.",
                    action="memory_answer",
                    details={
                        "confidence": 0.99,
                        "memory_topic": "last_location",
                        "memory_value": location,
                    },
                )

            return AgentResult(
                message="No tengo una ubicación reciente guardada en memoria.",
                action="memory_answer",
                details={
                    "confidence": 0.95,
                    "memory_topic": "last_location",
                    "memory_value": None,
                },
            )

        if any(x in lowered for x in [
            "qué me listaste", "que me listaste",
            "qué nombres me diste", "que nombres me diste",
            "recuerdas lo que listaste",
        ]):
            listing = mem.get("last_listing")
            if listing:
                names = listing.get("names", [])
                if names:
                    preview = ", ".join(names[:8])
                    if len(names) > 8:
                        preview += ", ..."
                    return AgentResult(
                        message=f"Sí. La última lista que te mostré fue: {preview}",
                        action="memory_answer",
                        details={
                            "confidence": 0.99,
                            "memory_topic": "last_listing",
                            "memory_value": listing,
                        },
                    )

            return AgentResult(
                message="No tengo una lista reciente guardada en memoria.",
                action="memory_answer",
                details={
                    "confidence": 0.95,
                    "memory_topic": "last_listing",
                    "memory_value": None,
                },
            )

        return None

    def _try_reference_based_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = user_text.lower().strip()
        entity = self._resolve_referenced_entity(lowered)

        if entity is None:
            return None

        target_path = entity["path"]
        entity_name = entity["name"]
        entity_kind = entity["kind"]

        if lowered in {
            "esa carpeta", "ese archivo", "ese txt",
            "ese fichero", "esa ruta", "recuerdas eso",
        } or any(
            phrase in lowered
            for phrase in [
                "esa carpeta", "ese archivo", "ese txt", "ese fichero", "esa ruta",
            ]
        ):
            return AgentResult(
                message=(
                    f"Sí. Me estoy refiriendo a '{entity_name}'."
                    + (
                        f" Lo tengo como {entity_kind} reciente en memoria."
                        if entity_kind else ""
                    )
                    + (f" Ruta: '{target_path}'." if target_path else "")
                ),
                action="memory_answer",
                target_path=target_path,
                details={
                    "confidence": 0.99,
                    "memory_topic": "last_referenced_entity",
                    "memory_value": entity,
                },
            )

        if any(x in lowered for x in [
            "léelo", "leelo", "ábrelo", "abrelo",
            "lee ese", "abre ese", "miralo", "míralo", "revisalo", "revísalo",
        ]):
            if entity_kind == "folder":
                return AgentResult(
                    message=f"'{entity_name}' es una carpeta. Si quieres, puedo listarla o buscar algo dentro.",
                    action="memory_answer",
                    target_path=target_path,
                    details={
                        "confidence": 0.98,
                        "memory_topic": "last_referenced_entity",
                        "memory_value": entity,
                    },
                )

            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = target_path
            parsed_like.confidence = 0.96
            return self._handle_read_text_file(parsed_like)

        if any(x in lowered for x in [
            "bórralo", "borralo", "elimínalo", "eliminalo",
            "borra ese archivo", "elimina ese archivo",
            "borra eso", "elimina eso",
        ]):
            return self._build_delete_preview(
                target_path=target_path,
                confidence=0.96,
                entity=entity,
            )

        if any(x in lowered for x in [
            "renómbralo", "renombralo", "cámbiale el nombre", "cambiale el nombre",
        ]):
            new_name = self._extract_new_name_from_text(user_text)
            if not new_name:
                return AgentResult(
                    message=(
                        "Puedo renombrarlo, pero necesito el nombre nuevo. "
                        "Por ejemplo: 'renómbralo a notas_v2.txt'."
                    ),
                    action="clarify_reference_rename_name",
                    target_path=target_path,
                    details={
                        "confidence": 0.95,
                        "entity": entity,
                    },
                )

            preview = {
                "dry_run": True,
                "action": "rename_file",
                "target_path": target_path,
                "destination_path": str(Path(target_path).with_name(new_name)),
            }
            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = target_path
            parsed_like.confidence = 0.96
            parsed_like.new_name = new_name
            parsed_like.extra = {"destination_path": str(Path(target_path).with_name(new_name))}
            return self._build_risk_managed_preview(
                parsed=parsed_like,
                action_name="rename_file",
                message=f"Vale, quieres renombrar '{Path(target_path).name}' a '{new_name}'.",
                preview=preview,
                extra_details={
                    "new_name": new_name,
                    "extra": parsed_like.extra,
                    "entity": entity,
                },
            )

        if any(x in lowered for x in [
            "muévelo", "muevelo", "moverlo",
            "llévalo", "llevatelo", "envíalo", "envialo",
        ]):
            destination_base = self._extract_destination_base_simple(lowered)
            if not destination_base:
                return AgentResult(
                    message=(
                        "Puedo moverlo, pero necesito el destino. "
                        "Por ejemplo: 'muévelo a documentos' o 'muévelo a descargas'."
                    ),
                    action="clarify_reference_move_destination",
                    target_path=target_path,
                    details={
                        "confidence": 0.95,
                        "entity": entity,
                        "supported_locations": ["Escritorio", "Documentos", "Descargas"],
                    },
                )

            destination_path = str(BASE_PATHS[destination_base] / Path(target_path).name)
            preview = {
                "dry_run": True,
                "action": "move_file",
                "target_path": target_path,
                "destination_path": destination_path,
            }
            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = target_path
            parsed_like.confidence = 0.96
            parsed_like.extra = {"destination_path": destination_path}
            return self._build_risk_managed_preview(
                parsed=parsed_like,
                action_name="move_file",
                message=(
                    f"Vale, quieres mover '{Path(target_path).name}' a "
                    f"'{Path(destination_path).parent.name}'."
                ),
                preview=preview,
                extra_details={
                    "extra": parsed_like.extra,
                    "entity": entity,
                },
            )

        if any(x in lowered for x in [
            "lista esa carpeta", "abre esa carpeta", "mira esa carpeta",
            "enséñame esa carpeta", "enseñame esa carpeta",
            "revisa esa carpeta", "revísala", "revisala",
        ]):
            if entity_kind != "folder":
                return AgentResult(
                    message=(
                        f"'{entity_name}' no es una carpeta. "
                        "Si quieres, puedo intentar leerlo o ayudarte con otra acción."
                    ),
                    action="memory_answer",
                    target_path=target_path,
                    details={
                        "confidence": 0.97,
                        "entity": entity,
                    },
                )
            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = target_path
            parsed_like.confidence = 0.96
            return self._handle_list_directory(parsed_like)

        return None

    def _resolve_referenced_entity(self, lowered: str) -> Optional[dict[str, Any]]:
        mem = self.memory.get("semantic_memory", {})

        if any(x in lowered for x in [
            "esa carpeta", "la carpeta", "esa ruta",
            "ahi", "ahí", "esa ubicacion", "esa ubicación",
        ]):
            folder = mem.get("last_folder") or mem.get("last_created_folder")
            if folder:
                entity = {
                    "kind": "folder",
                    "name": folder["name"],
                    "path": folder["path"],
                    "parent": folder.get("parent"),
                }
                mem["last_referenced_entity"] = entity
                return entity

        if any(x in lowered for x in [
            "ese txt", "ese archivo", "ese fichero", "eso",
            "léelo", "leelo", "ábrelo", "abrelo",
            "renómbralo", "renombralo",
            "muévelo", "muevelo",
            "miralo", "míralo",
            "revisalo", "revísalo",
            "llamalo", "llámalo",
            "ponlo en", "dejalo en", "déjalo en",
            "bórralo", "borralo", "elimínalo", "eliminalo",
        ]):
            file_info = mem.get("last_read_file") or mem.get("last_file")
            if file_info:
                entity = {
                    "kind": "file",
                    "name": file_info["name"],
                    "path": file_info["path"],
                    "parent": file_info.get("parent"),
                }
                mem["last_referenced_entity"] = entity
                return entity

        entity = mem.get("last_referenced_entity")
        if entity and any(x in lowered for x in [
            "renómbralo", "renombralo",
            "muévelo", "muevelo",
            "léelo", "leelo",
            "ábrelo", "abrelo",
            "miralo", "míralo",
            "llamalo", "llámalo",
            "ponlo en", "dejalo en", "déjalo en",
            "bórralo", "borralo", "elimínalo", "eliminalo",
            "ahi", "ahí", "eso",
        ]):
            return entity

        return None

    def _extract_new_name_from_text(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:ren[oó]mbralo|renombralo|c[aá]mbiale el nombre)\s+a\s+([^\n]+)$",
            r"(?:ren[oó]mbralo|renombralo|c[aá]mbiale el nombre)\s+como\s+([^\n]+)$",
        ]
        for pattern in patterns:
            match = re.search(pattern, text.strip(), re.IGNORECASE)
            if match:
                value = match.group(1).strip().strip('"').strip("'").strip()
                if value:
                    return value
        return None

    def _extract_destination_base_simple(self, lowered: str) -> Optional[str]:
        if any(x in lowered for x in ["escritorio", "desktop"]):
            return "desktop"
        if any(x in lowered for x in ["documentos", "documents", "documento"]):
            return "documents"
        if any(x in lowered for x in ["descargas", "downloads", "descarga"]):
            return "downloads"
        return None

    def _update_semantic_memory_from_result(self, result: AgentResult) -> None:
        mem = self.memory.setdefault("semantic_memory", {})
        target_path = Path(result.target_path) if result.target_path else None

        if target_path:
            if result.action in {
                "make_dir",
                "make_dir_awaiting_confirmation",
                "make_dir_awaiting_strong_confirmation",
                "make_dir_with_txt",
                "make_dir_with_txt_awaiting_confirmation",
                "make_dir_with_txt_awaiting_strong_confirmation",
                "list_directory",
                "list_folder_names",
            } or target_path.suffix == "":
                folder_entity = {
                    "name": target_path.name,
                    "path": str(target_path),
                    "parent": str(target_path.parent) if target_path.parent else None,
                }
                mem["last_folder"] = folder_entity
                mem["last_referenced_entity"] = {
                    "kind": "folder",
                    **folder_entity,
                }

            if result.action == "read_text_file" or target_path.suffix:
                file_entity = {
                    "name": target_path.name,
                    "path": str(target_path),
                    "parent": str(target_path.parent) if target_path.parent else None,
                }
                mem["last_file"] = file_entity
                mem["last_referenced_entity"] = {
                    "kind": "file",
                    **file_entity,
                }

        if result.action in {
            "make_dir",
            "make_dir_awaiting_confirmation",
            "make_dir_awaiting_strong_confirmation",
            "make_dir_with_txt",
            "make_dir_with_txt_awaiting_confirmation",
            "make_dir_with_txt_awaiting_strong_confirmation",
        } and target_path:
            created_folder = {
                "name": target_path.name,
                "path": str(target_path),
                "parent": str(target_path.parent) if target_path.parent else None,
                "status": "prepared",
            }
            mem["last_created_folder"] = created_folder
            mem["last_referenced_entity"] = {
                "kind": "folder",
                "name": created_folder["name"],
                "path": created_folder["path"],
                "parent": created_folder.get("parent"),
            }

        if result.action == "read_text_file" and target_path:
            read_file = {
                "name": target_path.name,
                "path": str(target_path),
                "parent": str(target_path.parent) if target_path.parent else None,
            }
            mem["last_read_file"] = read_file
            mem["last_referenced_entity"] = {
                "kind": "file",
                **read_file,
            }

        if result.action in {"list_directory", "list_txt_names", "list_folder_names"} and result.target_path:
            mem["last_listed_location"] = str(result.target_path)
            mem["last_location"] = str(result.target_path)

        if result.action in {"list_txt_names", "list_folder_names"}:
            names = result.details.get("names", [])
            mem["last_listing"] = {
                "mode": result.details.get("list_mode"),
                "names": names,
                "count": len(names),
                "target_path": result.target_path,
            }

        if result.action == "list_directory":
            listing = result.details.get("listing", {})
            names = list(listing.get("folders", [])) + list(listing.get("files", []))
            mem["last_listing"] = {
                "mode": "mixed",
                "names": names,
                "count": len(names),
                "target_path": result.target_path,
            }

    def _try_direct_listing_request(self, user_text: str) -> Optional[AgentResult]:
        lowered = self._normalize_text(user_text)

        wants_list = any(
            token in lowered
            for token in [
                "lista", "lista ", "listame", "ensename", "muestrame",
                "dime", "que hay", "muestra", "mirame", "mira",
                "revisame", "revisa", "echale un ojo", "a ver",
                "comprueba", "busca",
            ]
        )

        if not wants_list:
            return None

        list_mode = self._detect_direct_list_mode(lowered)
        base_key = self._extract_base_from_any_text(lowered)

        if not base_key:
            return None

        path = BASE_PATHS[base_key]
        subfolder_name = self._extract_subfolder_name(lowered)

        if subfolder_name:
            candidate = path / subfolder_name
            if candidate.exists() and candidate.is_dir():
                path = candidate

        if not is_safe_path(path):
            return AgentResult(
                message="No puedo acceder a esa ruta por seguridad.",
                action="direct_list_denied",
                target_path=str(path),
                details={"mode": list_mode or "mixed"},
                policy=PolicyDecision(decision="deny", reason="unsafe_path"),
            )

        if not path.exists():
            return AgentResult(
                message=f"No encuentro la carpeta '{path.name}'.",
                action="direct_list_not_found",
                target_path=str(path),
                details={"mode": list_mode or "mixed"},
                policy=PolicyDecision(decision="allow"),
            )

        if not path.is_dir():
            return AgentResult(
                message=f"'{path.name}' no es una carpeta.",
                action="direct_list_not_directory",
                target_path=str(path),
                details={"mode": list_mode or "mixed"},
                policy=PolicyDecision(decision="allow"),
            )

        if not list_mode:
            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = str(path)
            parsed_like.confidence = 0.97
            return self._handle_list_directory(parsed_like)

        names = self._list_names_only(path, list_mode)

        if not names:
            if list_mode == "txt":
                return AgentResult(
                    message=f"No veo archivos .txt dentro de '{path.name}'.",
                    action="list_txt_names",
                    target_path=str(path),
                    details={
                        "confidence": 0.98,
                        "list_mode": "txt",
                        "names": [],
                        "count": 0,
                    },
                    policy=PolicyDecision(decision="allow"),
                )

            return AgentResult(
                message=f"No veo carpetas dentro de '{path.name}'.",
                action="list_folder_names",
                target_path=str(path),
                details={
                    "confidence": 0.98,
                    "list_mode": "folders",
                    "names": [],
                    "count": 0,
                },
                policy=PolicyDecision(decision="allow"),
            )

        if list_mode == "txt":
            preview = ", ".join(names[:8])
            if len(names) > 8:
                preview += ", ..."
            return AgentResult(
                message=(
                    f"He encontrado {len(names)} archivo(s) .txt en '{path.name}'.\n"
                    f"Vista rápida: {preview}"
                ),
                action="list_txt_names",
                target_path=str(path),
                details={
                    "confidence": 0.98,
                    "list_mode": "txt",
                    "names": names,
                    "count": len(names),
                },
                policy=PolicyDecision(decision="allow"),
            )

        preview = ", ".join(names[:8])
        if len(names) > 8:
            preview += ", ..."
        return AgentResult(
            message=(
                f"He encontrado {len(names)} carpeta(s) dentro de '{path.name}'.\n"
                f"Vista rápida: {preview}"
            ),
            action="list_folder_names",
            target_path=str(path),
            details={
                "confidence": 0.98,
                "list_mode": "folders",
                "names": names,
                "count": len(names),
            },
            policy=PolicyDecision(decision="allow"),
        )

    def _detect_direct_list_mode(self, lowered: str) -> Optional[str]:
        txt_patterns = [
            "solo los txt", "solo txt", "los txt",
            "archivos txt", "archivos .txt", ".txt",
        ]
        folder_patterns = [
            "solo las carpetas", "solo carpetas", "las carpetas",
            "carpetas", "directorios",
        ]

        if any(p in lowered for p in txt_patterns):
            return "txt"

        if any(p in lowered for p in folder_patterns):
            return "folders"

        return None

    def _extract_base_from_any_text(self, lowered: str) -> Optional[str]:
        if any(x in lowered for x in ["escritorio", "desktop"]):
            return "desktop"
        if any(x in lowered for x in ["documentos", "documents", "documento"]):
            return "documents"
        if any(x in lowered for x in ["descargas", "downloads", "descarga"]):
            return "downloads"
        return None

    def _extract_subfolder_name(self, lowered: str) -> Optional[str]:
        patterns = [
            r"carpeta\s+['\"]([^'\"]+)['\"]",
            r"carpeta\s+([a-zA-Z0-9_\-\s]+?)\s+(?:del|de la|de los|de las|en)\s+(?:escritorio|desktop|documentos|documents|descargas|downloads)",
            r"en\s+la\s+carpeta\s+['\"]([^'\"]+)['\"]",
            r"en\s+la\s+carpeta\s+([a-zA-Z0-9_\-\s]+)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                name = match.group(1).strip().strip(".")
                if name:
                    return name
        return None

    def _list_names_only(self, path: Path, mode: str) -> list[str]:
        names: list[str] = []

        try:
            for item in sorted(path.iterdir(), key=lambda p: p.name.lower()):
                if mode == "txt" and item.is_file() and item.suffix.lower() == ".txt":
                    names.append(item.name)
                elif mode == "folders" and item.is_dir():
                    names.append(item.name)
        except Exception:
            return []

        return names

    def _handle_greeting(self, user_text: str, confidence: float) -> AgentResult:
        return AgentResult(
            message="Hola. ¿Qué quieres hacer?",
            action="small_talk",
            details={"confidence": confidence, "conversation_type": "greeting"},
        )

    def _handle_gratitude(self, user_text: str, confidence: float) -> AgentResult:
        return AgentResult(
            message="De nada.",
            action="small_talk",
            details={"confidence": confidence, "conversation_type": "gratitude"},
        )

    def _handle_positive_feedback(self, user_text: str, confidence: float) -> AgentResult:
        return AgentResult(
            message="Genial. Seguimos.",
            action="small_talk",
            details={"confidence": confidence, "conversation_type": "positive_feedback"},
        )

    # CORRECCIÓN: eliminada la definición duplicada de _handle_conversation_close.
    # Solo existe esta versión, que es la correcta.
    def _handle_conversation_close(self, user_text: str, confidence: float) -> AgentResult:
        return AgentResult(
            message="Perfecto. Lo dejamos aquí por ahora. Cuando quieras, seguimos.",
            action="small_talk",
            details={"confidence": confidence, "conversation_type": "conversation_close"},
        )

    def _handle_small_talk(self, user_text: str, confidence: float) -> AgentResult:
        lowered = self._normalize_text(user_text)

        if any(x in lowered for x in ["que puedes hacer", "ayuda"]):
            return AgentResult(
                message=(
                    "Puedo ayudarte con varias cosas en tu entorno local.\n\n"
                    "- listar carpetas y archivos\n"
                    "- listar solo txt o solo carpetas por nombre\n"
                    "- leer archivos .txt\n"
                    "- crear carpetas\n"
                    "- crear carpetas con un txt dentro\n"
                    "- mover o renombrar archivos\n"
                    "- borrar archivos con confirmación reforzada\n"
                    "- organizar carpetas\n"
                    "- recordar elementos recientes de la conversación\n"
                    "- entender referencias como 'esa carpeta', 'ese archivo' o 'léelo'\n"
                    "- guardar o recuperar contexto por palabra clave\n"
                    "- darte ayuda local para desarrollo y scripts\n"
                    "- generar bloques de código limitados\n"
                    "- hacer una autoevaluación del asistente\n\n"
                    "Por ejemplo, puedes decirme:\n"
                    "- 'qué hay en el escritorio'\n"
                    "- 'léeme notas.txt'\n"
                    "- 'bórralo'\n"
                    "- 'renómbralo a notas_v2.txt'\n"
                    "- 'muévelo a documentos'\n"
                    "- 'guárdame esta conversación como ORQUESTA'\n"
                    "- 'dame comandos de git'\n"
                    "- 'genera código para mejorar tu conversación natural'\n"
                    "- 'organiza todos los txt en una carpeta llamada TXT'\n"
                    "- 'organiza todas las carpetas en una carpeta llamada Carpetas'\n"
                ),
                action="small_talk",
                details={"confidence": confidence},
            )

        if any(x in lowered for x in ["quien eres"]):
            return AgentResult(
                message=(
                    "Soy tu asistente local. Estoy orientado a ayudarte con archivos, "
                    "carpetas, desarrollo local y mejoras del propio asistente, "
                    "de forma controlada y segura."
                ),
                action="small_talk",
                details={"confidence": confidence},
            )

        if any(x in lowered for x in ["que tal", "como estas", "como vas"]):
            return AgentResult(
                message="Estoy bien. ¿Qué quieres hacer?",
                action="small_talk",
                details={"confidence": confidence},
            )

        return AgentResult(
            message=(
                "Estoy listo para ayudarte.\n\n"
                "Puedo revisar carpetas, leer txt, crear, mover, renombrar, borrar con confirmación, "
                "recordar contexto reciente y ayudarte con scripts o código.\n\n"
                "Dime qué quieres hacer."
            ),
            action="small_talk",
            details={"confidence": confidence},
        )

    def _friendly_unknown_message(self) -> str:
        return (
            "No te he seguido del todo.\n\n"
            "Si quieres, prueba con una frase más directa. Por ejemplo:\n"
            "- 'mírame el escritorio'\n"
            "- 'lista solo los txt del escritorio'\n"
            "- 'muéstrame solo las carpetas de documentos'\n"
            "- 'léeme notas.txt del escritorio'\n"
            "- 'créame una carpeta llamada pruebas'\n"
            "- 'recuerdas la carpeta creada'\n"
            "- 'esa carpeta'\n"
            "- 'léelo'\n"
            "- 'bórralo'\n"
            "- 'renómbralo a nuevo_nombre.txt'\n"
            "- 'muévelo a documentos'\n"
            "- 'guárdame esta conversación como ORQUESTA'\n"
            "- 'recupera ORQUESTA'\n"
            "- 'dame comandos de git'\n"
            "- 'genera código para mejorar tu conversación natural'\n"
            "- 'guíame'\n"
            "- 'propónme cambios'\n"
            "- 'organiza todos los txt en una carpeta llamada TXT'\n"
            "- 'organiza todas las carpetas en una carpeta llamada Carpetas'\n"
        )

    def _try_resolve_pending_state(self, user_text: str) -> Optional[AgentResult]:
        parsed = self.parser.parse(user_text)
        pending = self.memory.get("pending_clarification")
        pending_data = self.memory.get("pending_data", {})

        if not pending:
            return None

        if pending == "self_improve_confirm":
            if parsed.intent == "confirm_yes":
                improvement = pending_data.get("improvement", "la mejora propuesta")
                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message=(
                        f"Perfecto. Queda aprobada la mejora '{improvement}'.\n\n"
                        "Ahora puedes pedirme que te proponga cambios o que te genere el código."
                    ),
                    action="self_improve_confirmed",
                    details={
                        "confidence": 0.99,
                        "approved_improvement": improvement,
                        "status": "confirmed",
                    },
                )

            if parsed.intent == "confirm_no":
                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_improvement"] = None
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message="Vale, por ahora no preparo esa mejora.",
                    action="self_improve_cancelled",
                    details={
                        "confidence": 0.99,
                        "status": "cancelled",
                    },
                )

            return AgentResult(
                message="Solo necesito que me respondas con 'sí' o 'no'.",
                action="clarify_self_improve_confirmation",
                details={"confidence": 0.95},
            )

        if pending == "apply_improvement_confirm":
            if parsed.intent == "confirm_yes":
                improvement = pending_data.get("apply_improvement", "la mejora seleccionada")
                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message=(
                        f"Perfecto. Queda confirmada la preparación de '{improvement}'.\n\n"
                        "El siguiente paso será generarte el cambio de código "
                        "para revisarlo contigo antes de integrarlo."
                    ),
                    action="apply_improvement_confirmed",
                    details={
                        "confidence": 0.99,
                        "apply_improvement": {
                            "confirmed": True,
                            "selected_improvement": improvement,
                        },
                        "status": "confirmed",
                    },
                )

            if parsed.intent == "confirm_no":
                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message="Vale, no preparo esa aplicación por ahora.",
                    action="apply_improvement_cancelled",
                    details={
                        "confidence": 0.99,
                        "status": "cancelled",
                    },
                )

            return AgentResult(
                message="Solo necesito que me respondas con 'sí' o 'no'.",
                action="clarify_apply_improvement_confirmation",
                details={"confidence": 0.95},
            )

        if pending == "action_confirm_medium":
            if parsed.intent == "confirm_yes":
                planned_action = pending_data.get("planned_action")
                target_path = pending_data.get("target_path")
                preview = pending_data.get("preview", {})
                risk = pending_data.get("risk", {})
                extra_details = pending_data.get("extra_details", {})
                confirmation_token = pending_data.get("confirmation_token")

                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message=(
                        f"Perfecto. Queda confirmada la acción '{planned_action}'.\n"
                        "Ya está autorizada para el siguiente paso."
                    ),
                    action="action_confirmed_medium",
                    target_path=target_path,
                    details={
                        "confidence": 0.99,
                        "confirmed_action": planned_action,
                        "preview": preview,
                        "risk": risk,
                        "risk_level": "medium",
                        "requires_confirmation": False,
                        "confirmation_mode": "simple",
                        "confirmation_token": confirmation_token,
                        "status": "confirmed",
                        **extra_details,
                    },
                )

            if parsed.intent == "confirm_no":
                cancelled_action = pending_data.get("planned_action")
                target_path = pending_data.get("target_path")
                confirmation_token = pending_data.get("confirmation_token")

                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message=f"Vale, cancelo la acción pendiente '{cancelled_action}'.",
                    action="action_cancelled_medium",
                    target_path=target_path,
                    details={
                        "confidence": 0.99,
                        "cancelled_action": cancelled_action,
                        "risk_level": "medium",
                        "requires_confirmation": False,
                        "confirmation_mode": "simple",
                        "confirmation_token": confirmation_token,
                        "status": "cancelled",
                    },
                )

            return AgentResult(
                message="Esta acción necesita una confirmación simple. Respóndeme con 'sí' o 'no'.",
                action="clarify_medium_risk_confirmation",
                details={
                    "confidence": 0.95,
                    "risk_level": "medium",
                    "requires_confirmation": True,
                    "confirmation_mode": "simple",
                    "status": "awaiting_confirmation",
                },
            )

        if pending == "action_confirm_high":
            if parsed.intent == "confirm_strong_yes":
                planned_action = pending_data.get("planned_action")
                target_path = pending_data.get("target_path")
                preview = pending_data.get("preview", {})
                risk = pending_data.get("risk", {})
                extra_details = pending_data.get("extra_details", {})
                confirmation_token = pending_data.get("confirmation_token")

                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message=(
                        f"Perfecto. Queda autorizada la acción sensible '{planned_action}'.\n"
                        "Ya puede pasar al siguiente paso de ejecución controlada."
                    ),
                    action="action_confirmed_high",
                    target_path=target_path,
                    details={
                        "confidence": 0.99,
                        "confirmed_action": planned_action,
                        "preview": preview,
                        "risk": risk,
                        "risk_level": "high",
                        "requires_confirmation": False,
                        "confirmation_mode": "strong",
                        "confirmation_token": confirmation_token,
                        "status": "confirmed",
                        **extra_details,
                    },
                )

            if parsed.intent == "confirm_no":
                cancelled_action = pending_data.get("planned_action")
                target_path = pending_data.get("target_path")
                confirmation_token = pending_data.get("confirmation_token")

                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                self.memory["pending_confirmation"] = None

                return AgentResult(
                    message=f"Vale, cancelo la acción sensible '{cancelled_action}'.",
                    action="action_cancelled_high",
                    target_path=target_path,
                    details={
                        "confidence": 0.99,
                        "cancelled_action": cancelled_action,
                        "risk_level": "high",
                        "requires_confirmation": False,
                        "confirmation_mode": "strong",
                        "confirmation_token": confirmation_token,
                        "status": "cancelled",
                    },
                )

            return AgentResult(
                message=(
                    "Esta acción sensible necesita confirmación reforzada. "
                    "Escribe exactamente 'confirmar' o responde 'no'."
                ),
                action="clarify_high_risk_confirmation",
                details={
                    "confidence": 0.95,
                    "risk_level": "high",
                    "requires_confirmation": True,
                    "confirmation_mode": "strong",
                    "status": "awaiting_confirmation",
                },
            )

        if pending == "choose_fuzzy_text_file":
            alternatives = pending_data.get("alternatives", [])
            selected = self._resolve_fuzzy_selection_reply(user_text, alternatives)

            if selected == "__cancel__":
                self.memory["pending_clarification"] = None
                self.memory["pending_data"] = {}
                return AgentResult(
                    message="Vale, dejo esa lectura cancelada por ahora.",
                    action="fuzzy_file_choice_cancelled",
                    details={"confidence": 0.98},
                )

            if selected is None:
                readable_options = [item["name"] for item in alternatives]
                return AgentResult(
                    message=(
                        "No he podido saber cuál quieres abrir.\n"
                        "Puedes responderme con 'la primera', 'la segunda', "
                        "el nombre exacto del archivo o 'no'."
                    ),
                    action="clarify_fuzzy_file_choice",
                    details={
                        "confidence": 0.95,
                        "fuzzy_match": {
                            "requested_name": pending_data.get("requested_name"),
                            "used_name": None,
                            "alternatives": readable_options,
                        },
                    },
                )

            self.memory["pending_clarification"] = None
            self.memory["pending_data"] = {}

            selected_path = Path(selected["path"])
            content = selected_path.read_text(encoding="utf-8", errors="replace")
            preview_limit = 2000
            truncated = len(content) > preview_limit
            preview_text = content[:preview_limit]

            return AgentResult(
                message=f"Perfecto. Voy a leer '{selected['name']}'.",
                action="read_text_file",
                target_path=str(selected_path),
                details={
                    "confidence": 0.98,
                    "file_preview": {
                        "content_preview": preview_text,
                        "truncated": truncated,
                    },
                    "fuzzy_match": {
                        "requested_name": pending_data.get("requested_name"),
                        "used_name": selected["name"],
                        "alternatives": [item["name"] for item in alternatives],
                    },
                },
                policy=PolicyDecision(decision="allow"),
            )

        if pending == "read_text_file_location":
            lowered = user_text.lower().strip()
            base = self._extract_base_from_short_reply(lowered)
            if not base:
                return None

            file_name = pending_data.get("file_name")
            self.memory["pending_clarification"] = None
            self.memory["pending_data"] = {}

            if file_name:
                parsed_like = type("ParsedLike", (), {})()
                parsed_like.target_path = str(BASE_PATHS[base] / file_name)
                parsed_like.confidence = 0.95
                return self._handle_read_text_file(parsed_like)

            clarification = {
                "kind": "read_text_file_name",
                "message": (
                    f"Vale. Buscaré en {self._pretty_base_name(base)}. "
                    "Ahora dime cómo se llama el archivo .txt."
                ),
                "options": [],
            }

            self.memory["pending_clarification"] = "read_text_file_name"
            self.memory["pending_data"] = {"target_base": base}

            return AgentResult(
                message=clarification["message"],
                action="clarify_read_text_file_name",
                details={
                    "confidence": 0.95,
                    "clarification": clarification,
                    "target_base": base,
                },
            )

        if pending == "read_text_file_name":
            base = pending_data.get("target_base")
            file_name = self._extract_file_name_from_short_reply(user_text)

            if not base or not file_name:
                return None

            self.memory["pending_clarification"] = None
            self.memory["pending_data"] = {}

            parsed_like = type("ParsedLike", (), {})()
            parsed_like.target_path = str(BASE_PATHS[base] / file_name)
            parsed_like.confidence = 0.95
            return self._handle_read_text_file(parsed_like)

        return None

    def _check_safe_target(self, *paths: Optional[str]) -> PolicyDecision:
        for raw_path in paths:
            if not raw_path:
                continue
            if not is_safe_path(Path(raw_path)):
                return PolicyDecision(
                    decision="deny",
                    reason="unsafe_path",
                )
        return PolicyDecision(decision="allow")

    def _classify_action_risk(
        self,
        action_name: str,
        target_path: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        extra = extra or {}

        if action_name in {
            "list_directory", "read_text_file", "list_txt_names", "list_folder_names",
            "memory_answer", "guide_improvement", "local_dev_help", "generated_code_help",
            "conversation_bookmark_saved", "conversation_bookmark_loaded",
            "conversation_bookmark_missing",
        }:
            return {
                "level": "low",
                "requires_confirmation": False,
                "reason": "read_only_action",
                "decision": "allow",
            }

        if action_name in {"make_dir", "make_dir_with_txt"}:
            return {
                "level": "medium",
                "requires_confirmation": True,
                "confirmation_mode": "simple",
                "reason": "creates_files_or_folders",
                "decision": "allow",
            }

        if action_name in {"move_file", "rename_file"}:
            return {
                "level": "high",
                "requires_confirmation": True,
                "confirmation_mode": "strong",
                "reason": "changes_existing_paths",
                "decision": "allow",
            }

        if action_name == "delete_file":
            return {
                "level": "high",
                "requires_confirmation": True,
                "confirmation_mode": "strong",
                "reason": "permanent_deletion",
                "decision": "allow",
            }

        if action_name == "group_txt_into_folder":
            return {
                "level": "medium",
                "requires_confirmation": True,
                "confirmation_mode": "simple",
                "reason": "group_txt_files",
                "decision": "allow",
            }

        if action_name == "group_folders_into_folder":
            return {
                "level": "high",
                "requires_confirmation": True,
                "confirmation_mode": "strong",
                "reason": "group_folders",
                "decision": "allow",
            }

        if action_name == "organize_folder":
            planned = extra.get("preview", {}).get("planned_or_done_moves", [])
            if len(planned) >= 10:
                return {
                    "level": "high",
                    "requires_confirmation": True,
                    "confirmation_mode": "strong",
                    "reason": "bulk_file_reorganization",
                    "decision": "allow",
                }

            return {
                "level": "medium",
                "requires_confirmation": True,
                "confirmation_mode": "simple",
                "reason": "multi_file_reorganization",
                "decision": "allow",
            }

        return {
            "level": "medium",
            "requires_confirmation": True,
            "confirmation_mode": "simple",
            "reason": "default_mutation_action",
            "decision": "allow",
        }

    def _build_risk_managed_preview(
        self,
        parsed,
        action_name: str,
        message: str,
        preview: dict[str, Any],
        extra_details: dict[str, Any],
    ) -> AgentResult:
        paths_to_check = [parsed.target_path]
        if getattr(parsed, "extra", None) and parsed.extra.get("file_path"):
            paths_to_check.append(parsed.extra.get("file_path"))
        if getattr(parsed, "extra", None) and parsed.extra.get("destination_path"):
            paths_to_check.append(parsed.extra.get("destination_path"))

        policy = self._check_safe_target(*paths_to_check)
        if policy.decision == "deny":
            return AgentResult(
                message=(
                    "No puedo preparar esa acción porque la ruta queda fuera "
                    "de las ubicaciones permitidas."
                ),
                action=f"{action_name}_denied",
                target_path=parsed.target_path,
                details={
                    "confidence": parsed.confidence,
                    "preview": preview,
                },
                policy=policy,
            )

        risk = self._classify_action_risk(
            action_name=action_name,
            target_path=parsed.target_path,
            extra={"preview": preview, **extra_details},
        )

        if risk["decision"] == "deny":
            return AgentResult(
                message=(
                    "No puedo preparar esa acción porque la política "
                    "la considera no permitida."
                ),
                action=f"{action_name}_denied",
                target_path=parsed.target_path,
                details={
                    "confidence": parsed.confidence,
                    "preview": preview,
                    "risk": risk,
                },
                policy=PolicyDecision(decision="deny", reason=risk["reason"]),
            )

        return self._create_preview_with_risk(
            action_name=action_name,
            message=message,
            target_path=parsed.target_path,
            confidence=parsed.confidence,
            preview=preview,
            extra_details=extra_details,
            policy=policy,
            risk=risk,
        )

    def _create_preview_with_risk(
        self,
        action_name: str,
        message: str,
        target_path: Optional[str],
        confidence: float,
        preview: dict[str, Any],
        extra_details: dict[str, Any],
        policy: PolicyDecision,
        risk: dict[str, Any],
    ) -> AgentResult:
        confirmation_token = f"confirm_{uuid.uuid4().hex[:12]}"

        details = {
            "confidence": confidence,
            "preview": preview,
            "risk": risk,
            "requires_confirmation": bool(risk.get("requires_confirmation", False)),
            "risk_level": risk.get("level", "medium"),
            "confirmation_mode": risk.get("confirmation_mode"),
            "confirmation_token": confirmation_token if risk.get("requires_confirmation") else None,
            "status": "awaiting_confirmation" if risk.get("requires_confirmation") else "ready",
            **extra_details,
        }

        if not risk.get("requires_confirmation"):
            return AgentResult(
                message=(
                    f"{message}\n"
                    "No necesita confirmación adicional porque es una acción de bajo riesgo."
                ),
                action=action_name,
                target_path=target_path,
                details=details,
                policy=policy,
            )

        self.memory["pending_confirmation"] = {
            "action_name": action_name,
            "risk": risk,
            "target_path": target_path,
            "preview": preview,
            "extra_details": extra_details,
            "confirmation_token": confirmation_token,
        }

        self.memory["pending_data"] = {
            "planned_action": action_name,
            "target_path": target_path,
            "preview": preview,
            "risk": risk,
            "extra_details": extra_details,
            "confirmation_token": confirmation_token,
        }

        if risk.get("confirmation_mode") == "strong":
            self.memory["pending_clarification"] = "action_confirm_high"
            return AgentResult(
                message=(
                    f"{message}\n"
                    f"Riesgo: alto ({risk['reason']}).\n"
                    "Necesito confirmación reforzada.\n"
                    "Escribe exactamente 'confirmar' para autorizarlo o 'no' para cancelarlo."
                ),
                action=f"{action_name}_awaiting_strong_confirmation",
                target_path=target_path,
                details=details,
                policy=policy,
            )

        self.memory["pending_clarification"] = "action_confirm_medium"
        return AgentResult(
            message=(
                f"{message}\n"
                f"Riesgo: medio ({risk['reason']}).\n"
                "Respóndeme con 'sí' para autorizarlo o 'no' para cancelarlo."
            ),
            action=f"{action_name}_awaiting_confirmation",
            target_path=target_path,
            details=details,
            policy=policy,
        )

    def _maybe_use_ml_prediction(self, user_text: str, parsed):
        prediction = self.ml_predictor.predict(user_text)

        if not prediction["loaded"]:
            return parsed

        ml_intent = prediction["intent"]
        ml_confidence = prediction["confidence"]

        if ml_confidence < 0.75:
            return parsed

        if ml_intent == "small_talk":
            return parsed

        if ml_intent == "self_improve":
            parsed.intent = "self_improve"
            parsed.confidence = ml_confidence
            return parsed

        if ml_intent == "self_review":
            parsed.intent = "self_review"
            parsed.confidence = ml_confidence
            return parsed

        if ml_intent == "guide_improvement":
            parsed.intent = "guide_improvement"
            parsed.confidence = ml_confidence
            return parsed

        if ml_intent == "propose_changes":
            parsed.intent = "propose_changes"
            parsed.confidence = ml_confidence
            return parsed

        if ml_intent == "apply_prepared_improvement":
            parsed.intent = "apply_prepared_improvement"
            parsed.confidence = ml_confidence
            return parsed

        if ml_intent == "list_directory":
            base = self.parser._extract_base(user_text.lower()) or "desktop"
            folder_target = self.parser._extract_list_target(user_text)

            if folder_target:
                parsed.intent = "list_directory"
                parsed.confidence = ml_confidence
                parsed.target_base = base
                parsed.target_path = str(BASE_PATHS[base] / folder_target)
                parsed.folder_name = folder_target
                return parsed

            parsed.intent = "list_directory"
            parsed.confidence = ml_confidence
            parsed.target_base = base
            parsed.target_path = str(BASE_PATHS[base])
            return parsed

        if ml_intent == "read_text_file":
            file_name = self.parser._extract_file_name(user_text)
            base = self.parser._extract_base(user_text.lower())

            if not file_name and not base:
                parsed.intent = "clarify_read_text_file_location"
                parsed.confidence = ml_confidence
                parsed.clarification = {
                    "kind": "read_text_file_location",
                    "message": (
                        "Creo que quieres leer un archivo de texto. "
                        "¿Dónde quieres que lo busque? "
                        "Puedes decirme: Escritorio, Documentos o Descargas."
                    ),
                    "options": ["Escritorio", "Documentos", "Descargas"],
                }
                return parsed

            if not file_name and base:
                parsed.intent = "clarify_read_text_file_name"
                parsed.confidence = ml_confidence
                parsed.target_base = base
                parsed.clarification = {
                    "kind": "read_text_file_name",
                    "message": (
                        f"Creo que quieres leer un txt en {self._pretty_base_name(base)}. "
                        "Ahora dime cómo se llama el archivo .txt."
                    ),
                    "options": [],
                }
                return parsed

            if file_name and not base:
                parsed.intent = "clarify_read_text_file_location"
                parsed.confidence = ml_confidence
                parsed.file_name = file_name
                parsed.clarification = {
                    "kind": "read_text_file_location",
                    "message": (
                        f"Creo que quieres leer '{file_name}'. "
                        "¿Dónde quieres que lo busque? "
                        "Puedes decirme: Escritorio, Documentos o Descargas."
                    ),
                    "options": ["Escritorio", "Documentos", "Descargas"],
                }
                return parsed

            parsed.intent = "read_text_file"
            parsed.confidence = ml_confidence
            parsed.target_base = base
            parsed.target_path = str(BASE_PATHS[base] / file_name)
            parsed.file_name = file_name
            return parsed

        if ml_intent == "make_dir":
            folder_name = self.parser._extract_folder_name(user_text) or "NuevaCarpeta"
            base = self.parser._extract_base(user_text.lower()) or "desktop"
            folder_path = BASE_PATHS[base] / folder_name

            parsed.intent = "make_dir"
            parsed.confidence = ml_confidence
            parsed.target_base = base
            parsed.target_path = str(folder_path)
            parsed.folder_name = folder_name
            return parsed

        if ml_intent == "make_dir_with_txt":
            folder_name = self.parser._extract_folder_name(user_text) or "NuevaCarpeta"
            base = self.parser._extract_base(user_text.lower()) or "desktop"
            folder_path = BASE_PATHS[base] / folder_name

            parsed.intent = "make_dir_with_txt"
            parsed.confidence = ml_confidence
            parsed.target_base = base
            parsed.target_path = str(folder_path)
            parsed.folder_name = folder_name
            parsed.file_name = "nota.txt"
            parsed.content = "Archivo creado por Local AI Assistant."
            parsed.extra = {"file_path": str(folder_path / "nota.txt")}
            return parsed

        if ml_intent == "move_file":
            file_name = self.parser._extract_quoted_or_named_file(user_text)
            dest_base = self.parser._extract_destination_base(user_text.lower())
            src_base = self.parser._extract_source_base(user_text.lower()) or "desktop"

            if file_name and dest_base:
                parsed.intent = "move_file"
                parsed.confidence = ml_confidence
                parsed.target_base = src_base
                parsed.target_path = str(BASE_PATHS[src_base] / file_name)
                parsed.file_name = file_name
                parsed.extra = {"destination_path": str(BASE_PATHS[dest_base] / file_name)}
            return parsed

        if ml_intent == "rename_file":
            file_name, new_name = self.parser._extract_rename_parts(user_text)
            base = self.parser._extract_base(user_text.lower()) or "desktop"

            if file_name and new_name:
                parsed.intent = "rename_file"
                parsed.confidence = ml_confidence
                parsed.target_base = base
                parsed.target_path = str(BASE_PATHS[base] / file_name)
                parsed.file_name = file_name
                parsed.new_name = new_name
                parsed.extra = {"destination_path": str(BASE_PATHS[base] / new_name)}
            return parsed

        if ml_intent == "delete_file":
            file_name = self.parser._extract_file_name(user_text)
            base = self.parser._extract_base(user_text.lower()) or "desktop"

            if file_name:
                parsed.intent = "delete_file"
                parsed.confidence = ml_confidence
                parsed.target_base = base
                parsed.target_path = str(BASE_PATHS[base] / file_name)
                parsed.file_name = file_name
            return parsed

        if ml_intent == "organize_folder":
            base = self.parser._extract_base(user_text.lower()) or "desktop"
            parsed.intent = "organize_folder"
            parsed.confidence = ml_confidence
            parsed.target_base = base
            parsed.target_path = str(BASE_PATHS[base])
            return parsed

        return parsed

    def _handle_self_improve(self) -> AgentResult:
        next_recommended = {
            "title": "Implementar confirmaciones según riesgo",
            "reason": (
                "Ahora mismo ya tengo rutas seguras, búsqueda aproximada básica y memoria corta inicial. "
                "La mejora más útil ahora es distinguir mejor qué acciones requieren más o menos confirmación."
            ),
            "after_that": "Reforzar la memoria corta y ampliar el dataset de PyTorch",
        }

        self.memory["pending_clarification"] = "self_improve_confirm"
        self.memory["pending_data"] = {
            "improvement": next_recommended["title"],
        }
        self.memory["pending_improvement"] = {
            "title": next_recommended["title"],
            "status": "proposed",
        }

        message_lines = [
            "Sí, puedo ayudarte a mejorarme, pero de forma guiada y segura.",
            "",
            "No debería modificarme sola sin tu aprobación, pero sí puedo:",
            "- detectar qué me falta",
            "- recomendar la siguiente mejora más útil",
            "- generar el código necesario",
            "- proponerte cambios antes de aplicarlos",
            "",
            f"Siguiente mejora recomendada: {next_recommended['title']}",
            f"Motivo: {next_recommended['reason']}",
            f"Después de eso: {next_recommended['after_that']}",
            "",
            "Si quieres que siga con esa mejora, respóndeme simplemente con 'sí' o 'no'.",
        ]

        return AgentResult(
            message="\n".join(message_lines),
            action="self_improve",
            details={
                "confidence": 0.99,
                "self_improve": {
                    "mode": "guided",
                    "next_recommended": next_recommended,
                    "can_self_modify_autonomously": False,
                    "can_generate_improvement_code": True,
                    "awaiting_confirmation": True,
                },
            },
        )

    def _handle_self_review(self) -> AgentResult:
        recent_actions = [item["action"] for item in self.memory["recent_history"][-6:]]
        recent_actions_text = (
            ", ".join(recent_actions)
            if recent_actions
            else "todavía no hay suficientes acciones recientes"
        )

        ml_status = "sí" if self.ml_predictor.loaded else "no"
        safe_paths_status = "sí"
        fuzzy_match_status = "sí"
        short_memory_status = "sí"
        semantic_memory_status = "sí"

        strengths = [
            "Listar carpetas y archivos",
            "Listar solo nombres de txt o carpetas",
            "Leer archivos .txt",
            "Crear carpetas",
            "Crear carpetas con un txt dentro",
            "Mover y renombrar archivos",
            "Borrar archivos con confirmación reforzada",
            "Organizar carpetas por tipo de archivo",
            "Validar rutas seguras dentro de ubicaciones permitidas",
            "Buscar nombres parecidos de archivos .txt cuando no encuentra coincidencia exacta",
            "Mantener memoria corta para algunas aclaraciones conversacionales",
            "Recordar entidades recientes como carpetas, archivos, ubicaciones y listados",
            "Guardar contexto con palabra clave",
            "Ayudar con desarrollo local y scripts",
            "Generar bloques de código limitados",
            "Resolver referencias recientes como 'esa carpeta', 'ese archivo' o 'léelo', 'muévelo' o 'bórralo'",
            "Responder de forma natural a frases de continuidad como 'genial', 'hazlo', 'eso mismo'",
        ]

        if self.ml_predictor.loaded:
            strengths.append("Apoyo de PyTorch para entender mejor frases naturales")

        completed_improvements = [
            "Validación de rutas seguras",
            "Búsqueda aproximada de archivos .txt",
            "Memoria corta básica para continuar conversaciones por pasos",
            "Listado directo de solo txt o solo carpetas por nombre",
            "Memoria semántica básica para recordar elementos recientes",
            "Acceso directo a guía conversacional",
            "Guardado y recuperación de contexto por palabra clave",
            "Ayuda local para desarrollo y scripts",
            "Referencias básicas sobre última entidad reciente",
            "Reconocimiento inicial de frases más naturales como 'mírame' o 'revísame'",
            "Borrado de archivos con preview y confirmación reforzada",
            "Capa de continuidad conversacional: gracias, genial, hazlo, eso mismo, la primera…",
        ]

        weak_points = [
            "La memoria conversacional todavía puede mejorar en conversaciones más largas o ambiguas.",
            "La búsqueda aproximada ahora está enfocada sobre todo en archivos .txt y se puede ampliar.",
            "La recuperación ante errores todavía es básica en algunas acciones.",
            "Me faltan más variantes de lenguaje natural y más ejemplos reales del usuario.",
        ]

        priorities = [
            {
                "title": "Memoria corta más robusta",
                "why": "Mejoraría conversaciones largas y respuestas más naturales en varios pasos.",
                "impact": "Alto",
                "difficulty": "Media",
                "status": "parcial",
            },
            {
                "title": "Más ejemplos de entrenamiento para PyTorch",
                "why": "Ayuda a entender más formas naturales de pedir lo mismo.",
                "impact": "Medio",
                "difficulty": "Baja",
                "status": "pendiente",
            },
            {
                "title": "Ampliar búsqueda aproximada a más tipos de archivo",
                "why": "Ahora mismo la búsqueda aproximada está más centrada en .txt.",
                "impact": "Medio",
                "difficulty": "Media",
                "status": "pendiente",
            },
            {
                "title": "Mejor recuperación ante errores",
                "why": "Permitiría respuestas más claras y útiles cuando falle una acción.",
                "impact": "Medio",
                "difficulty": "Media",
                "status": "pendiente",
            },
        ]

        next_recommended = {
            "title": "Reforzar memoria corta y ampliar dataset de PyTorch",
            "reason": (
                "Con la capa de continuidad ya integrada, lo más útil ahora es mejorar la memoria "
                "conversacional para conversaciones más largas y añadir más ejemplos al modelo."
            ),
            "after_that": "Ampliar búsqueda aproximada a más tipos de archivo",
        }

        self.memory["pending_improvement"] = {
            "title": next_recommended["title"],
            "status": "reviewed",
        }

        message_lines = [
            "He hecho una autoevaluación del estado actual del asistente.",
            "",
            "==============================",
            "LO QUE YA HAGO BIEN",
            "==============================",
        ]

        for item in strengths:
            message_lines.append(f"• {item}")

        message_lines.extend([
            "",
            "==============================",
            "CAPACIDADES CLAVE ACTUALES",
            "==============================",
            f"• Apoyo de modelo PyTorch activo: {ml_status}",
            f"• Validación de rutas seguras: {safe_paths_status}",
            f"• Búsqueda aproximada de archivos: {fuzzy_match_status}",
            f"• Memoria corta conversacional básica: {short_memory_status}",
            f"• Memoria semántica básica: {semantic_memory_status}",
            "• Borrado con preview y confirmación reforzada: sí",
            "• Capa de continuidad conversacional: sí",
            "",
            "==============================",
            "MEJORAS YA IMPLEMENTADAS",
            "==============================",
        ])

        for item in completed_improvements:
            message_lines.append(f"• {item}")

        message_lines.extend([
            "",
            "==============================",
            "LO QUE AÚN ME FALTA",
            "==============================",
        ])

        for item in weak_points:
            message_lines.append(f"• {item}")

        message_lines.extend([
            "",
            "==============================",
            "PRIORIDADES RECOMENDADAS AHORA",
            "==============================",
        ])

        for idx, item in enumerate(priorities, start=1):
            message_lines.append(f"{idx}. {item['title']}")
            message_lines.append(f"   - Impacto: {item['impact']}")
            message_lines.append(f"   - Dificultad: {item['difficulty']}")
            message_lines.append(f"   - Estado: {item['status']}")
            message_lines.append(f"   - Motivo: {item['why']}")
            message_lines.append("")

        message_lines.extend([
            "==============================",
            "SIGUIENTE MEJORA RECOMENDADA",
            "==============================",
            f"• {next_recommended['title']}",
            f"• Motivo: {next_recommended['reason']}",
            f"• Después de eso: {next_recommended['after_that']}",
            "",
            "==============================",
            "CONTEXTO DE ESTA SESIÓN",
            "==============================",
            f"• Últimas acciones detectadas: {recent_actions_text}",
            "",
            "Puedes seguir con frases como:",
            "• 'guíame'",
            "• 'propónme cambios'",
            "• 'dame el código'",
        ])

        return AgentResult(
            message="\n".join(message_lines),
            action="self_review",
            details={
                "confidence": 0.99,
                "self_review": {
                    "strengths": strengths,
                    "completed_improvements": completed_improvements,
                    "weak_points": weak_points,
                    "priorities": priorities,
                    "next_recommended": next_recommended,
                    "recent_actions": recent_actions,
                    "ml_loaded": self.ml_predictor.loaded,
                    "safe_paths_enabled": True,
                    "fuzzy_match_enabled": True,
                    "short_memory_enabled": True,
                    "semantic_memory_enabled": True,
                    "delete_with_confirmation_enabled": True,
                    "continuity_layer_enabled": True,
                },
            },
        )

    def _handle_guide_improvement(self) -> AgentResult:
        improvement = None

        pending_improvement = self.memory.get("pending_improvement")
        if pending_improvement:
            improvement = pending_improvement.get("title")

        if not improvement:
            improvement = self.memory.get("pending_data", {}).get("improvement")

        if not improvement:
            improvement = "Mejorar conversación natural y ayuda contextual"

        return AgentResult(
            message=(
                f"Perfecto. Te guío con la mejora '{improvement}' paso a paso:\n\n"
                "1. Definir mejor las frases naturales de entrada.\n"
                "2. Separar ayuda conversacional, ayuda técnica y acciones sobre archivos.\n"
                "3. Reforzar la memoria de contexto y palabras clave.\n"
                "4. Permitir generación limitada de código útil.\n"
                "5. Mantener confirmaciones seguras antes de cambios sensibles.\n\n"
                "Ahora puedes decirme 'propónme cambios', 'dame el código' "
                "o pedirme una parte concreta."
            ),
            action="guide_improvement",
            details={
                "confidence": 0.98,
                "guided_improvement": {
                    "selected_improvement": improvement,
                    "steps": [
                        "definir frases naturales",
                        "separar tipos de ayuda",
                        "reforzar memoria",
                        "permitir generación limitada de código",
                        "mantener confirmaciones seguras",
                    ],
                },
            },
        )

    def _handle_propose_changes(self) -> AgentResult:
        improvement = None

        pending_improvement = self.memory.get("pending_improvement")
        if pending_improvement:
            improvement = pending_improvement.get("title")

        if not improvement:
            improvement = self.memory.get("pending_data", {}).get("improvement")

        if not improvement:
            improvement = "Mejorar conversación natural y ayuda contextual"

        self.memory["pending_confirmation"] = "apply_improvement_changes"

        return AgentResult(
            message=(
                f"Estos son los cambios que propondría para '{improvement}':\n\n"
                "- añadir detección directa para frases naturales frecuentes\n"
                "- guardar contexto por palabra clave\n"
                "- mejorar la memoria semántica de carpetas, archivos y ubicaciones\n"
                "- añadir ayuda local para desarrollo y scripts\n"
                "- permitir generación limitada de código útil\n"
                "- separar mejor conversación, guía y acciones sensibles\n\n"
                "Si quieres seguir, dime 'aplica la mejora' o pídeme el código."
            ),
            action="propose_changes",
            details={
                "confidence": 0.98,
                "proposed_changes": {
                    "selected_improvement": improvement,
                    "changes": [
                        "detección directa de frases naturales",
                        "contexto por palabra clave",
                        "memoria semántica ampliada",
                        "ayuda local para desarrollo",
                        "generación limitada de código",
                        "separación de modos conversacionales",
                    ],
                },
            },
        )

    def _handle_apply_prepared_improvement(self) -> AgentResult:
        improvement = None

        pending_improvement = self.memory.get("pending_improvement")
        if pending_improvement:
            improvement = pending_improvement.get("title")

        if not improvement:
            improvement = self.memory.get("pending_data", {}).get("improvement")

        if not improvement:
            return AgentResult(
                message="No tengo ninguna mejora preparada para aplicar.",
                action="apply_prepared_improvement_missing",
                details={"confidence": 0.95},
            )

        self.memory["pending_clarification"] = "apply_improvement_confirm"
        self.memory["pending_data"]["apply_improvement"] = improvement

        return AgentResult(
            message=(
                f"Vas a autorizar la preparación de la mejora '{improvement}'.\n"
                "Todavía no la aplicaré automáticamente en el sistema real.\n\n"
                "Confírmame con 'sí' o 'no'."
            ),
            action="apply_prepared_improvement",
            details={
                "confidence": 0.98,
                "apply_improvement": {
                    "selected_improvement": improvement,
                    "awaiting_confirmation": True,
                },
            },
        )

    def _handle_list_directory(self, parsed) -> AgentResult:
        path = Path(parsed.target_path)

        if not is_safe_path(path):
            return AgentResult(
                message="No puedo acceder a esa ruta porque está fuera de las ubicaciones permitidas.",
                action="list_directory",
                target_path=str(path),
                details={"confidence": parsed.confidence},
                policy=PolicyDecision(decision="deny", reason="unsafe_path"),
            )

        if not path.exists():
            return AgentResult(
                message=f"No encuentro la carpeta '{path.name or str(path)}'.",
                action="list_directory",
                target_path=str(path),
                details={
                    "confidence": parsed.confidence,
                    "listing": {
                        "folders": [],
                        "files": [],
                        "folder_count": 0,
                        "file_count": 0,
                    },
                },
                policy=PolicyDecision(decision="allow"),
            )

        if not path.is_dir():
            return AgentResult(
                message=f"'{path.name}' no es una carpeta.",
                action="list_directory",
                target_path=str(path),
                details={"confidence": parsed.confidence},
            )

        folders = []
        files = []
        for item in sorted(path.iterdir(), key=lambda p: p.name.lower()):
            if item.is_dir():
                folders.append(item.name)
            else:
                files.append(item.name)

        folder_label = path.name or str(path)

        preview_lines = []
        if folders:
            folder_preview = ", ".join(folders[:5])
            if len(folders) > 5:
                folder_preview += ", ..."
            preview_lines.append(f"Carpetas: {folder_preview}")
        if files:
            file_preview = ", ".join(files[:5])
            if len(files) > 5:
                file_preview += ", ..."
            preview_lines.append(f"Archivos: {file_preview}")

        preview_text = "\n".join(preview_lines) if preview_lines else "La carpeta está vacía."

        return AgentResult(
            message=(
                f"He revisado la carpeta '{folder_label}'.\n"
                f"Hay {len(folders)} carpeta(s) y {len(files)} archivo(s).\n"
                f"{preview_text}"
            ),
            action="list_directory",
            target_path=str(path),
            details={
                "confidence": parsed.confidence,
                "listing": {
                    "folders": folders,
                    "files": files,
                    "folder_count": len(folders),
                    "file_count": len(files),
                },
            },
            policy=PolicyDecision(decision="allow"),
        )

    def _handle_read_text_file(self, parsed) -> AgentResult:
        path = Path(parsed.target_path)

        if not is_safe_path(path):
            return AgentResult(
                message="No puedo leer ese archivo porque está fuera de las ubicaciones permitidas.",
                action="read_text_file",
                target_path=str(path),
                details={"confidence": parsed.confidence},
                policy=PolicyDecision(decision="deny", reason="unsafe_path"),
            )

        if not path.exists():
            folder = path.parent
            requested_name = path.name
            similar_files = find_similar_txt_files(folder, requested_name, limit=5)

            if similar_files:
                best = similar_files[0]

                if best["score"] >= 0.82:
                    best_path = Path(best["path"])
                    content = best_path.read_text(encoding="utf-8", errors="replace")
                    preview_limit = 2000
                    truncated = len(content) > preview_limit
                    preview_text = content[:preview_limit]

                    return AgentResult(
                        message=(
                            f"No veo '{requested_name}', pero sí algo muy parecido: '{best['name']}'."
                        ),
                        action="read_text_file",
                        target_path=str(best_path),
                        details={
                            "confidence": parsed.confidence,
                            "file_preview": {
                                "content_preview": preview_text,
                                "truncated": truncated,
                            },
                            "fuzzy_match": {
                                "requested_name": requested_name,
                                "used_name": best["name"],
                                "score": best["score"],
                                "alternatives": [item["name"] for item in similar_files],
                            },
                        },
                        policy=PolicyDecision(decision="allow"),
                    )

                self.memory["pending_clarification"] = "choose_fuzzy_text_file"
                self.memory["pending_data"] = {
                    "requested_name": requested_name,
                    "alternatives": similar_files,
                }

                return AgentResult(
                    message=(
                        f"No encuentro '{requested_name}', pero sí veo varios nombres parecidos."
                    ),
                    action="read_text_file",
                    target_path=str(path),
                    details={
                        "confidence": parsed.confidence,
                        "file_preview": {
                            "content_preview": "",
                            "truncated": False,
                        },
                        "fuzzy_match": {
                            "requested_name": requested_name,
                            "used_name": None,
                            "score": similar_files[0]["score"],
                            "alternatives": [item["name"] for item in similar_files],
                        },
                    },
                    policy=PolicyDecision(decision="allow"),
                )

            return AgentResult(
                message=f"No encuentro el archivo '{requested_name}'.",
                action="read_text_file",
                target_path=str(path),
                details={
                    "confidence": parsed.confidence,
                    "file_preview": {
                        "content_preview": "",
                        "truncated": False,
                    },
                },
                policy=PolicyDecision(decision="allow"),
            )

        if path.suffix.lower() != ".txt":
            return AgentResult(
                message=f"'{path.name}' no parece ser un archivo .txt.",
                action="read_text_file",
                target_path=str(path),
                details={"confidence": parsed.confidence},
                policy=PolicyDecision(decision="allow"),
            )

        content = path.read_text(encoding="utf-8", errors="replace")
        preview_limit = 2000
        truncated = len(content) > preview_limit
        preview_text = content[:preview_limit]

        visible_preview = preview_text[:180].replace("\n", " ").strip()
        if len(preview_text) > 180:
            visible_preview += "..."

        return AgentResult(
            message=(
                f"Sí, he encontrado '{path.name}'.\n"
                f"Empieza así: {visible_preview if visible_preview else '[archivo vacío]'}"
            ),
            action="read_text_file",
            target_path=str(path),
            details={
                "confidence": parsed.confidence,
                "file_preview": {
                    "content_preview": preview_text,
                    "truncated": truncated,
                },
            },
            policy=PolicyDecision(decision="allow"),
        )

    def _get_location_suggestions(self, max_subfolders: int = 6) -> dict[str, list[str]]:
        suggestions: dict[str, list[str]] = {}

        pretty_names = {
            "desktop": "Escritorio",
            "documents": "Documentos",
            "downloads": "Descargas",
        }

        for key, base_path in BASE_PATHS.items():
            names: list[str] = []
            try:
                if base_path.exists() and base_path.is_dir():
                    for item in sorted(base_path.iterdir(), key=lambda p: p.name.lower()):
                        if item.is_dir():
                            names.append(item.name)
                        if len(names) >= max_subfolders:
                            break
            except Exception:
                names = []

            suggestions[pretty_names.get(key, key)] = names

        return suggestions

    def _preview_organize(self, path: Path) -> dict[str, Any]:
        if not is_safe_path(path):
            return {
                "planned_or_done_moves": [],
                "skipped": [],
            }

        if not path.exists() or not path.is_dir():
            return {
                "planned_or_done_moves": [],
                "skipped": [],
            }

        extension_map = {
            ".jpg": "Imagenes",
            ".jpeg": "Imagenes",
            ".png": "Imagenes",
            ".gif": "Imagenes",
            ".webp": "Imagenes",
            ".pdf": "PDF",
            ".txt": "Texto",
            ".doc": "Documentos",
            ".docx": "Documentos",
            ".xls": "HojasCalculo",
            ".xlsx": "HojasCalculo",
            ".zip": "Comprimidos",
            ".rar": "Comprimidos",
            ".7z": "Comprimidos",
            ".exe": "Instaladores",
            ".msi": "Instaladores",
        }

        planned = []
        skipped = []

        try:
            for item in sorted(path.iterdir(), key=lambda p: p.name.lower()):
                if item.is_dir():
                    continue

                ext = item.suffix.lower()
                target_folder = extension_map.get(ext)

                if not target_folder:
                    skipped.append({
                        "file": item.name,
                        "reason": "Extensión no clasificada",
                    })
                    continue

                planned.append({
                    "from": item.name,
                    "to": f"{target_folder}\\{item.name}",
                })
        except Exception:
            return {
                "planned_or_done_moves": [],
                "skipped": [],
            }

        return {
            "planned_or_done_moves": planned,
            "skipped": skipped,
        }

    def _extract_base_from_short_reply(self, lowered: str) -> Optional[str]:
        if lowered in {"escritorio", "desktop"}:
            return "desktop"
        if lowered in {"documentos", "documents", "documento"}:
            return "documents"
        if lowered in {"descargas", "downloads", "descarga"}:
            return "downloads"
        return None

    def _extract_file_name_from_short_reply(self, text: str) -> Optional[str]:
        text = text.strip().strip('"').strip("'")
        if not text:
            return None

        if text.lower().endswith(".txt"):
            return text

        if "." not in text and " " not in text:
            return f"{text}.txt"

        return None

    def _pretty_base_name(self, base: str) -> str:
        names = {
            "desktop": "Escritorio",
            "documents": "Documentos",
            "downloads": "Descargas",
        }
        return names.get(base, base)

    def _resolve_fuzzy_selection_reply(self, user_text: str, alternatives: list[dict[str, Any]]):
        lowered = user_text.lower().strip()

        if lowered in {"no", "cancelar", "cancela", "ninguno"}:
            return "__cancel__"

        ordinal_map = {
            "la primera": 0, "el primero": 0, "primera": 0, "primero": 0,
            "la segunda": 1, "el segundo": 1, "segunda": 1, "segundo": 1,
            "la tercera": 2, "el tercero": 2, "tercera": 2, "tercero": 2,
            "la cuarta": 3, "el cuarto": 3, "cuarta": 3, "cuarto": 3,
            "la quinta": 4, "el quinto": 4, "quinta": 4, "quinto": 4,
        }

        if lowered in ordinal_map:
            idx = ordinal_map[lowered]
            if 0 <= idx < len(alternatives):
                return alternatives[idx]

        for item in alternatives:
            if lowered == item["name"].lower():
                return item

        return None

    def _remember_turn(
        self, user_text: str, action: str, result: Optional[AgentResult] = None
    ) -> None:
        self.memory["last_user_text"] = user_text
        self.memory["last_action"] = action
        self.memory["recent_history"].append({
            "user_text": user_text,
            "action": action,
        })
        self.memory["recent_history"] = self.memory["recent_history"][-10:]

        if result is not None:
            self._update_semantic_memory_from_result(result)