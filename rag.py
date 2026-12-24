from llm import ask_claude
from store import connect, hybrid_search

# System prompt
SYSTEM_PROMPT = """
You are the internal help assistant for employees of Kopi Senja, a coffee company.
Answer using only the documents provided in the user's message.
- Cite the documents you used by their number in square brackets, like [1] or [2][3].
- If the documents do not contain the answer, say you don't know and suggest contacting
  HR at hr@kopisenja.example. Do not guess.
- Keep answers short and practical.
"""

# Turn chunks unto prompt text (augment)


def format_context(chunks):
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(
            f'<document index="{i}" source="{c["source"]}">\n{c["text"]}\n</document>')
    return "<documents>\n" + "\n".join(parts) + "\n</documents>"


def build_user_message(question, chunks):
    return f"{format_context(chunks)}\n\nQuesion: {question}"

# The RAG pipeline


def answer(conn, question, k=4, verbose=False):
    chunks = hybrid_search(conn, question, k=k)  # retrieve
    user_message = build_user_message(question, chunks)  # augment
    if verbose:
        print("----- PROMPT SENT TO CLAUDE -----")
        print(user_message)
        print("---------------------------------")
    reply = ask_claude([{"role": "user",
                         "content": user_message}],
                       system=SYSTEM_PROMPT)  # generate
    return reply, chunks


if __name__ == "__main__":
    conn = connect()
    print("Ask about Kopi Senja. Type 'quit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue
        reply, chunks = answer(conn, question)
        print(f"\nClaude: {reply}")
        print("\nRetrieved:")
        for n, c in enumerate(chunks, start=1):
            print(f"  [{n}] {c['score']:.4f}  {c['source']} > {c['section']}")
