# Replaces openai.OpenAI with a client that returns scripted replies, so the post's parsing, retry and evaluation code runs without a key.
import json, sys, types


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


def _category(text):
    t = text.lower()
    if any(w in t for w in ("charged", "invoice", "refund", "plan expired", "factura")):
        return "billing"
    if any(w in t for w in ("log in", "password")):
        return "account"
    if any(w in t for w in ("dark mode", "please add")):
        return "feature_request"
    if any(w in t for w in ("button", "error", "bug")):
        return "technical"
    return "general"


def _reply(messages, kwargs):
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    last = messages[-1]["content"]
    if kwargs.get("response_format"):
        if "ticket classifier" in system:
            return json.dumps({"category": _category(last), "confidence": "high"})
        return json.dumps({"category": _category(last)})
    if "Answer:" in last:
        return "12 pens times 3.5 packs is 42. Answer: 42"
    if "numbered sources" in system:
        return "The Pro plan costs 49 dollars a month [1]."
    if "sentiment" in system:
        return "Neutral"
    return "ok"


class _Completions:
    def create(self, model=None, messages=None, **kwargs):
        return _Response(_reply(messages, kwargs))


class _FakeOpenAI:
    def __init__(self, *args, **kwargs):
        self.chat = types.SimpleNamespace(completions=_Completions())


import openai
openai.OpenAI = _FakeOpenAI
