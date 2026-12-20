import anthropic
from config import CLAUDE_MODEL

client = anthropic.Anthropic()

FALLBACK = dict(betas=["server-side-fallback-2026-07-01"],
                fallbacks="default")


def _params(messages, system, effort, max_tokens):
    params = dict(model=CLAUDE_MODEL, max_tokens=max_tokens,
                  messages=messages,
                  output_config={"effort": effort})  # low / medium / high

    if system:
        params["system"] = system
    return params


def ask_claude(messages, system=None, effort="low"):
    """Send messages, return the reply text."""
    response = client.beta.messages.create(**_params(messages, system,
                                                     effort, 16000), **FALLBACK)
    if response.stop_reason == "refusal":
        return "[Claude declined to answer this request.]"
    return "".join(b.text for b in response.content if
                   b.type == "text")


def stream_claude(messages, system=None, effort="low"):
    """Same, but yields text piece by piece as it's generated (used in Step 8)."""
    with client.beta.messages.stream(**_params(messages, system,
                                               effort, 64000), **FALLBACK) as stream:
        for text in stream.text_stream:
            yield text
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n[Claude declined to answer this request.]"
