from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from apps.agent.orchestrator import LocalAgent
from apps.agent.preference_updater import PreferenceUpdater
from apps.agent.small_talk import get_small_talk_response
from apps.tools.file_tools import (
    organize_folder_by_type,
    make_directory,
    create_text_file,
    move_file_to,
    rename_file_to,
)


DEBUG = False


def debug_print(message: str) -> None:
    if DEBUG:
        print(message)


def _safe_name(path_str: str | None, fallback: str = "elemento") -> str:
    if not path_str:
        return fallback
    return Path(path_str).name or path_str


def _normalize_action_name(action: str) -> str:
    if action.endswith("_awaiting_confirmation"):
        return action.removesuffix("_awaiting_confirmation")
    if action.endswith("_awaiting_strong_confirmation"):
        return action.removesuffix("_awaiting_strong_confirmation")
    return action


def _print_listing(listing: dict) -> None:
    folders = listing.get("folders", [])
    files = listing.get("files", [])
    folder_count = listing.get("folder_count", len(folders))
    file_count = listing.get("file_count", len(files))

    print("\nAsistente > Esto es lo que he encontrado:")

    if folder_count:
        print(f"  Carpetas ({folder_count}):")
        for name in folders[:15]:
            print(f"    - {name}")
        if folder_count > 15:
            print(f"    ... y {folder_count - 15} más")

    if file_count:
        print(f"  Archivos ({file_count}):")
        for name in files[:15]:
            print(f"    - {name}")
        if file_count > 15:
            print(f"    ... y {file_count - 15} más")

    if folder_count == 0 and file_count == 0:
        print("  La carpeta está vacía.")


def _print_file_preview(preview: dict) -> None:
    content = preview.get("content_preview", "")
    truncated = preview.get("truncated", False)

    if not content:
        print("\nAsistente > El archivo está vacío.")
        return

    print("\nAsistente > Aquí tienes el contenido del archivo:\n")
    print(content)

    if truncated:
        print("\nAsistente > He mostrado solo una parte para que sea más cómodo de leer.")


def _print_organize_preview(preview: dict) -> None:
    planned = preview.get("planned_or_done_moves", [])
    skipped = preview.get("skipped", [])

    if planned:
        print("\nAsistente > Esto es lo que movería:")
        for item in planned[:10]:
            print(f"  - {item['from']} -> {item['to']}")
        if len(planned) > 10:
            print(f"  ... y {len(planned) - 10} más")

    unknown = [
        item for item in skipped
        if "Extensión no clasificada" in item.get("reason", "")
    ]
    if unknown:
        print("\nAsistente > Hay algunos archivos que no tengo claro cómo clasificar:")
        for item in unknown[:10]:
            print(f"  - {item['file']}")
        if len(unknown) > 10:
            print(f"  ... y {len(unknown) - 10} más")


def _print_fuzzy_match(fuzzy_match: dict) -> None:
    requested_name = fuzzy_match.get("requested_name")
    used_name = fuzzy_match.get("used_name")
    alternatives = fuzzy_match.get("alternatives", [])

    if used_name:
        print(
            f"\nAsistente > No encontré exactamente '{requested_name}', "
            f"pero usé '{used_name}' porque se parece mucho."
        )
    elif alternatives:
        print(
            f"\nAsistente > No encontré exactamente '{requested_name}', "
            "pero sí estos nombres parecidos:"
        )
        for name in alternatives:
            print(f"  - {name}")


def _show_clarification(result) -> bool:
    if not result.details:
        return False

    clarification = result.details.get("clarification")
    if not clarification:
        return False

    message = clarification.get("message", result.message)
    print(f"\nAsistente > {message}")

    options = clarification.get("options", [])
    if options:
        print("\nOpciones:")
        for option in options:
            print(f"  - {option}")

    suggestions = clarification.get("suggestions", {})
    for location_name, folders in suggestions.items():
        if folders:
            print(f"\nDentro de {location_name}:")
            for folder in folders:
                print(f"  - {folder}")

    return True


def show_decision(result) -> None:
    if _show_clarification(result):
        return

    print(f"\nAsistente > {result.message}")

    if result.details and result.details.get("listing"):
        _print_listing(result.details["listing"])

    if result.details and result.details.get("fuzzy_match"):
        _print_fuzzy_match(result.details["fuzzy_match"])

    if result.details and result.details.get("file_preview"):
        _print_file_preview(result.details["file_preview"])

    if result.details and result.details.get("preview"):
        preview = result.details["preview"]
        base_action = _normalize_action_name(result.action)

        if base_action == "organize_folder":
            _print_organize_preview(preview)
        elif DEBUG:
            print("\n[DEBUG] Vista previa interna:")
            print(preview)

    if DEBUG:
        if result.details and "confidence" in result.details:
            print(f"\n[DEBUG] confianza: {result.details['confidence']:.2f}")

        if result.details and result.details.get("effective_rules"):
            print("\n[DEBUG] Preferencias activas:")
            for k, v in result.details["effective_rules"].items():
                print(f"  - {k}: {v}")

        if result.details and result.details.get("analysis"):
            print("\n[DEBUG] Resumen interno:")
            for k, v in result.details["analysis"].items():
                print(f"  - {k}: {v}")

        if result.details and result.details.get("self_review"):
            print("\n[DEBUG] self_review:")
            print(result.details["self_review"])

        if result.details and result.details.get("self_improve"):
            print("\n[DEBUG] self_improve:")
            print(result.details["self_improve"])


def looks_like_preference_command(text: str) -> bool:
    lowered = text.lower()
    triggers = [
        "recuerda que",
        "no muevas",
        "sí mueve",
        "si mueve",
        "no toques",
        "ignora la carpeta",
        "mover instaladores",
    ]
    return any(trigger in lowered for trigger in triggers)


def _execute_prepared_action(agent: LocalAgent, pending_info: dict[str, Any]) -> None:
    action_name = pending_info.get("action_name")
    target_path = pending_info.get("target_path")
    preview = pending_info.get("preview", {})
    extra_details = pending_info.get("extra_details", {})

    if not action_name:
        print("\nAsistente > Había una confirmación pendiente, pero no tengo la acción preparada.")
        return

    if action_name == "organize_folder" and target_path:
        prefs = extra_details.get("effective_rules", {})
        executed = organize_folder_by_type(
            target_path,
            dry_run=False,
            preferences=prefs,
        )
        moved = executed.get("moved_count", 0)
        skipped = executed.get("skipped_count", 0)
        print(
            f"\nAsistente > He terminado de organizar la carpeta. "
            f"Movidos: {moved}. Omitidos: {skipped}."
        )
        debug_print(f"[DEBUG] organize_folder result: {executed}")
        return

    if action_name == "make_dir" and target_path:
        executed = make_directory(target_path, dry_run=False)
        name = _safe_name(target_path, "nueva carpeta")
        print(f"\nAsistente > He creado la carpeta '{name}'.")
        debug_print(f"[DEBUG] make_dir result: {executed}")
        return

    if action_name == "make_dir_with_txt" and target_path:
        file_path = extra_details.get("extra", {}).get("file_path") or preview.get("file_path")

        if not file_path:
            print("\nAsistente > No he podido crear el archivo de texto porque falta la ruta interna.")
            return

        make_directory(target_path, dry_run=False)
        executed = create_text_file(
            file_path,
            content=extra_details.get("content", ""),
            dry_run=False,
        )
        name = _safe_name(target_path, "nueva carpeta")
        txt_name = _safe_name(file_path, "archivo de texto")
        print(f"\nAsistente > He creado la carpeta '{name}' y el archivo '{txt_name}'.")
        debug_print(f"[DEBUG] make_dir_with_txt result: {executed}")
        return

    if action_name == "move_file" and target_path:
        destination_path = extra_details.get("extra", {}).get("destination_path") or preview.get("destination_path")

        if not destination_path:
            print("\nAsistente > No he podido mover el archivo porque falta la ruta de destino.")
            return

        executed = move_file_to(
            target_path,
            destination_path,
            dry_run=False,
        )
        src = _safe_name(target_path, "archivo")
        dst_folder = Path(destination_path).parent.name or "destino"
        print(f"\nAsistente > He movido '{src}' a '{dst_folder}'.")
        debug_print(f"[DEBUG] move_file result: {executed}")
        return

    if action_name == "rename_file" and target_path:
        new_name = extra_details.get("new_name")
        if not new_name:
            destination_path = extra_details.get("extra", {}).get("destination_path") or preview.get("destination_path")
            if destination_path:
                new_name = Path(destination_path).name

        if not new_name:
            print("\nAsistente > No he podido renombrar el archivo porque falta el nuevo nombre.")
            return

        executed = rename_file_to(
            target_path,
            new_name,
            dry_run=False,
        )
        src = _safe_name(target_path, "archivo")
        print(f"\nAsistente > He renombrado '{src}' a '{new_name}'.")
        debug_print(f"[DEBUG] rename_file result: {executed}")
        return

    print("\nAsistente > He entendido la acción, pero todavía no tengo esa ejecución final conectada.")


def maybe_execute_after_agent_response(agent: LocalAgent, result) -> None:
    if result.policy.decision == "deny":
        if result.policy.reason == "unsafe_path":
            print(
                "\nAsistente > He bloqueado esa acción por seguridad, "
                "porque la ruta está fuera de las ubicaciones permitidas."
            )
        else:
            print("\nAsistente > No puedo ejecutar esa acción por una restricción de seguridad.")
        return

    if result.action in {"action_confirmed_medium", "action_confirmed_high"}:
        pending_info = agent.memory.get("pending_confirmation")
        if not pending_info:
            print(
                "\nAsistente > Había una confirmación aceptada, "
                "pero no encuentro la acción preparada para ejecutarla."
            )
            return

        _execute_prepared_action(agent, pending_info)
        agent.memory["pending_confirmation"] = None
        return

    if result.action.endswith("_awaiting_confirmation") or result.action.endswith("_awaiting_strong_confirmation"):
        return

    base_action = _normalize_action_name(result.action)

    if base_action in {
        "list_directory",
        "read_text_file",
        "unknown",
        "clarify_read_text_file_location",
        "clarify_read_text_file_name",
        "clarify_self_improve_confirmation",
        "clarify_fuzzy_file_choice",
        "fuzzy_file_choice_cancelled",
        "self_review",
        "self_improve",
        "self_improve_confirmed",
        "self_improve_cancelled",
        "guide_improvement",
        "propose_changes",
        "apply_prepared_improvement",
        "memory_answer",
        "small_talk",
        "conversation_bookmark_saved",
        "conversation_bookmark_loaded",
        "conversation_bookmark_missing",
        "local_dev_help",
        "generated_code_help",
        "apply_improvement_confirmed",
        "apply_improvement_cancelled",
    }:
        return


def main() -> None:
    agent = LocalAgent()
    pref_updater = PreferenceUpdater()

    print(
        "\nAsistente > Hola. Soy tu asistente local. "
        "Puedo hablar contigo y ayudarte con archivos, carpetas y organización. "
        "Escribe 'salir' para terminar."
    )

    while True:
        try:
            user_text = input("\nTú > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nAsistente > Hasta luego.")
            break

        if not user_text:
            continue

        if user_text.lower() in {"salir", "exit", "quit"}:
            print("\nAsistente > Hasta luego.")
            break

        small_talk = get_small_talk_response(user_text)
        if small_talk is not None and not looks_like_preference_command(user_text):
            print(f"\nAsistente > {small_talk}")
            continue

        if looks_like_preference_command(user_text):
            msg = pref_updater.update_from_text(user_text)
            print(f"\nAsistente > {msg}")
            continue

        try:
            result = agent.handle(user_text)
            show_decision(result)
            maybe_execute_after_agent_response(agent, result)
        except Exception as e:
            if DEBUG:
                print(f"\nAsistente > Error interno: {type(e).__name__}: {e}")
            else:
                print(
                    "\nAsistente > He entendido parte de lo que quieres, "
                    "pero ha fallado algo al prepararlo."
                )


if __name__ == "__main__":
    main()