import anthropic

client = anthropic.Anthropic()  # reads Anthropic API key from env

response = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=1000,
    messages=[{"role": "user",
               "content": "In one sentence, what is RAG?"}],
)

# a list of blocks (thinking, text, etc)
print("CONTENT BLOCKS:", response.content)
print("STOP REASON: ", response.stop_reason)  # why is stopped
print("USAGE: ", response.usage)  # input/output tokens

for block in response.content:
    if block.type == "text":
        print("\nANSWER:", block.text)
