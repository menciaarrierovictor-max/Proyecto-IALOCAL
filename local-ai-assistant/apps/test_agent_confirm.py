from apps.agent.orchestrator import LocalAgent
from apps.tools.file_tools import organize_folder_by_type

agent = LocalAgent()

result = agent.handle("organizame el escritorio")

print("\nMENSAJE:")
print(result.message)

print("\nDECISION:")
print(result.policy.decision)

if result.details and result.details.get("effective_rules"):
    print("\nPREFERENCIAS ACTIVAS:")
    print(result.details["effective_rules"])

if result.details and result.details.get("analysis"):
    print("\nRESUMEN:")
    print(result.details["analysis"])

if result.details and result.details.get("preview"):
    preview = result.details["preview"]

    otros = [
        item for item in preview.get("skipped", [])
        if "Extensión no clasificada" in item.get("reason", "")
    ]

    if otros:
        print("\nARCHIVOS NO CLASIFICADOS:")
        for item in otros:
            print(f"- {item['file']} -> {item['reason']}")

confirm = input("\n¿Quieres ejecutar la organización real? (s/n): ").strip().lower()

if confirm == "s" and result.target_path:
    executed = organize_folder_by_type(
        result.target_path,
        dry_run=False,
        preferences=result.details.get("effective_rules", {}) if result.details else {},
    )
    print("\nEJECUTADO:")
    print(f"Movidos: {executed['moved_count']}")
    print(f"Omitidos: {executed['skipped_count']}")
else:
    print("\nCancelado. No se hicieron cambios.")