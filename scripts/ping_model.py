from upgrade_assistant.generation.answer import gemini_generator

gen = gemini_generator()
print(gen("Reply with JSON only.", 'Return {"ok": true}'))
