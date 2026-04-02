from __future__ import annotations


def get_small_talk_response(user_text: str) -> str | None:
    text = user_text.strip().lower()

    greetings = {
        "hola",
        "buenas",
        "hey",
        "holi",
        "buenos dias",
        "buenas tardes",
        "buenas noches",
    }
    thanks = {
        "gracias",
        "muchas gracias",
        "thanks",
    }
    goodbyes = {
        "adios",
        "adiós",
        "hasta luego",
        "nos vemos",
        "chao",
    }

    if text in greetings or any(text.startswith(g) for g in greetings):
        return "Hola. ¿Qué necesitas que haga?"

    if "que tal" in text or "qué tal" in text or "como estas" in text or "cómo estás" in text:
        return "Estoy bien y listo para ayudarte. ¿Qué quieres hacer?"

    if text in thanks or any(text.startswith(t) for t in thanks):
        return "De nada."

    if text in goodbyes:
        return "Hasta luego."

    if "que puedes hacer" in text or "qué puedes hacer" in text or text == "ayuda":
        return (
            "Puedo ayudarte a organizar carpetas, listar contenido, leer archivos txt, "
            "crear carpetas y archivos, mover y renombrar archivos, y recordar algunas preferencias tuyas."
        )

    if "quien eres" in text or "quién eres" in text:
        return (
            "Soy tu asistente local. Estoy pensado para ayudarte con tareas de archivos, "
            "carpetas y organización, con límites y confirmaciones."
        )

    return None