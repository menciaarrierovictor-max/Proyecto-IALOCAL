from apps.agent.orchestrator import LocalAgent

agent = LocalAgent()

result = agent.handle("organizame el escritorio")

print("MENSAJE:")
print(result.message)
print("\nDECISION:")
print(result.policy.decision)
print("\nDETALLES:")
print(result.details)