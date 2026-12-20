from llm import ask_claude

question = "How many days of annual leave do Kopi Senja employees get and can I carry unused days over?"

print("=== 1. Without context ===")
print(ask_claude([{"role": "user",
                  "content": question}]))

print("=== 2. With the document pasted into the prompt ===")
doc = open("data/leave_policy.md").read()
prompt = f"<document>\n{doc}\n</document>\n\nUsing only the document above, answer: {question}"
print(ask_claude([{"role": "user",
                   "content": prompt}]))
