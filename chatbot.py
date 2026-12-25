from llm import ask_claude, stream_claude
from rag import SYSTEM_PROMPT, build_user_message
from store import connect, hybrid_search

MAX_TURNS = 6

REWRITE_PROMPT = """
Rewrite the user's latest question so it can be understood without the conversation.
- Replace words like "it", "they" or "that" with what they refer to.
- If the question is already clear on its own, return it unchanged.
- Return only the question. Do not answer it.
"""

# Rewrite the question


def rewrite_query(history, question):
    if not history:
        return question
    conversation = "\n".join(
        f"{m['role']}: {m['content']}" for m in history)
    prompt = (
        f"<conversation>\n{conversation}\n</conversation>\n\n" f"Latest question: {question}")
    return ask_claude([{"role": "user",
                        "content": prompt}],
                      system=REWRITE_PROMPT).strip()

# One full run


def chat_turn(conn, history, question):
    search_query = rewrite_query(history, question)
    if search_query != question:
        print(f" (searching for: {search_query})")

    chunks = hybrid_search(conn, search_query, k=4)
    messages = history + [{"role": "user",
                           "content": build_user_message(question, chunks)}]

    print("\nClaude: ", end="", flush=True)
    reply = ""
    for piece in stream_claude(messages, system=SYSTEM_PROMPT):
        print(piece, end="", flush=True)
        reply += piece
    print()

    for n, c in enumerate(chunks, start=1):
        if f"[{n}]" in reply:
            print(f"  [{n}] {c['source']} > {c['section']}")
    return reply

# The chat loop


def main():
    conn = connect()
    history = []
    print("Kopi Senja assistant. Commands: /reset, /quit")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question == "/quit":
            break
        if question == "/reset":
            history = []
            print("Memory cleared.")
            continue

        reply = chat_turn(conn, history, question)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": reply})
        history = history[-MAX_TURNS * 2:]


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBye!")
