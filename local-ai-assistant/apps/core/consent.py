def consent_message(especificacion: dict) -> str:
    # especificacion: dict con keys: change_summary, method_steps, reason_signals, risk_level, data_not_access, rollback
    lines = []
    lines.append("Solicitud de permiso\n")

    lines.append("Qué voy a cambiar:")
    lines.append(f"- {especificacion['change_summary']}\n")

    lines.append("Cómo lo haré:")
    for i, step in enumerate(especificacion.get("method_steps", []), 1):
        lines.append(f"- Paso {i}: {step}")
    lines.append("")

    lines.append("Por qué lo sugiero:")
    for s in especificacion.get("reason_signals", []):
        lines.append(f"- {s}")
    lines.append("")

    lines.append("Impacto y riesgo:")
    lines.append(f"- Riesgo: {especificacion.get('risk_level', 'R1')}")
    rb = especificacion.get("rollback")
    lines.append(f"- Reversible: {'Sí' if rb else 'Depende'}")
    if rb:
        lines.append(f"- Cómo revertir: {rb}")
    lines.append("")

    lines.append("Qué NO voy a tocar:")
    for s in especificacion.get("data_not_access", []):
        lines.append(f"- {s}")

    return "\n".join(lines)