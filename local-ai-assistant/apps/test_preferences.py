from apps.agent.preference_updater import PreferenceUpdater
from apps.agent.memory import MemoryStore

updater = PreferenceUpdater()
memory = MemoryStore()

print("\nANTES:")
print(memory.data)

msg = updater.update_from_text("recuerda que no muevas pdf del escritorio")
print("\nRESPUESTA DEL AGENTE:")
print(msg)

memory.reload()

print("\nDESPUÉS:")
print(memory.data)