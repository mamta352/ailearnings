# Replaces openai.OpenAI with a fake that labels sentiment by keyword; with examples it also recognises Mixed.
import types, openai


class _Msg:
    def __init__(self, c):
        self.content = c


class _Resp:
    def __init__(self, c):
        self.choices = [types.SimpleNamespace(message=_Msg(c))]


def _label(text, has_examples):
    t = text.lower()
    if " but " in t:
        return "Mixed" if has_examples else "Negative"
    if any(w in t for w in ("broke", "stopped")):
        return "Negative"
    if any(w in t for w in ("great", "love", "perfectly")):
        return "Positive"
    return "Neutral"


class _Completions:
    def create(self, model=None, messages=None, **kw):
        system = messages[0]["content"]
        last = messages[-1]["content"]
        if "sentiment" in system:
            return _Resp(_label(last, any(m["role"] == "assistant" for m in messages)))
        return _Resp('{"company": "Stripe", "role": "Senior ML Engineer"}')


class _Fake:
    def __init__(self, *a, **k):
        self.chat = types.SimpleNamespace(completions=_Completions())


openai.OpenAI = _Fake
