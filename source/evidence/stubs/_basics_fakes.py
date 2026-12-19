# Fake openai.OpenAI for the Module 1 lessons: plain replies, token usage and streaming, no key needed.
import types
import openai


def _tokens(text):
    return max(1, len(text.split()))


def _reply_text(messages):
    last = messages[-1]["content"]
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    if "one sentence" in system.lower():
        return "Retrieval finds relevant passages before the model answers."
    if "refund" in last.lower():
        return "Refunds are accepted within 30 days of purchase."
    return "Here is a short answer to: " + last[:40]


def _usage(messages, text):
    p = sum(_tokens(m["content"]) for m in messages)
    c = _tokens(text)
    return types.SimpleNamespace(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)


class _Completions:
    def create(self, model=None, messages=None, stream=False, **kwargs):
        text = _reply_text(messages)
        if stream:
            words = text.split(" ")
            chunks = [types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=w + " "), finish_reason=None)]) for w in words]
            chunks.append(types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=None), finish_reason="stop")]))
            return iter(chunks)
        message = types.SimpleNamespace(role="assistant", content=text, tool_calls=None)
        return types.SimpleNamespace(
            model=model, choices=[types.SimpleNamespace(message=message, finish_reason="stop")], usage=_usage(messages, text))


class _FakeOpenAI:
    def __init__(self, *args, **kwargs):
        self.chat = types.SimpleNamespace(completions=_Completions())


openai.OpenAI = _FakeOpenAI
