# Fake openai.OpenAI for the Module 2 lessons: classifies support tickets by keyword, differs by model name, returns usage.
import json, types
import openai

_calls = {}


def _category(text, model, system):
    t = text.lower()
    if any(w in t for w in ("charged", "billed", "invoice")):
        if "cancelled" in t and model == "small-model" and "Examples" not in system:
            return "account"
        return "billing"
    if any(w in t for w in ("log in", "password")):
        return "account"
    if any(w in t for w in ("button", "error", "crash")):
        return "technical"
    if "please add" in t:
        return "feature_request"
    return "other"


def _tokens(text):
    return max(1, len(text.split()))


class _Completions:
    def create(self, model=None, messages=None, response_format=None, **kwargs):
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        last = messages[-1]["content"]
        if "Answer:" in last and "step by step" in last.lower():
            text = "12 pens at 3.5 each is 42. Answer: 42"
        elif "Classify" in system:
            user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            if "RETRY-TEST" in user:
                _calls[user] = _calls.get(user, 0) + 1
                text = "not json" if _calls[user] == 1 else json.dumps({"category": "other"})
            else:
                text = json.dumps({"category": _category(user, model, system)})
        else:
            text = "ok"
        usage = types.SimpleNamespace(prompt_tokens=sum(_tokens(m["content"]) for m in messages), completion_tokens=_tokens(text))
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text), finish_reason="stop")], usage=usage)


class _FakeOpenAI:
    def __init__(self, *args, **kwargs):
        self.chat = types.SimpleNamespace(completions=_Completions())


openai.OpenAI = _FakeOpenAI
