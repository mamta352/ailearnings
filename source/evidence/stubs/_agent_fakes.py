# Fake openai.OpenAI that answers with scripted tool calls, so the Module 4 agent code runs without a key.
import json, re, types
import openai


class _Function:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = json.dumps(arguments)


class _ToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.type = "function"
        self.function = _Function(name, arguments)


class _Message:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Response:
    def __init__(self, message):
        self.choices = [types.SimpleNamespace(message=message)]


def _scripted(messages, tools):
    names = {t["function"]["name"] for t in tools or []}
    user = next(m["content"] for m in messages if m["role"] == "user")
    last = messages[-1]
    done = [m for m in messages if m["role"] == "tool"]
    if last["role"] == "tool":
        if last["content"].startswith("error:"):
            return _Message(content="I could not complete that: " + last["content"])
        data = json.loads(last["content"]) if last["content"].startswith("{") else {"result": last["content"]}
        if "total" in data and "doubled" in user.lower() and "calculate" in names and len(done) == 1:
            return _Message(tool_calls=[_ToolCall("call_2", "calculate", {"expression": f"{data['total']} * 2"})])
        return _Message(content="Result: " + last["content"])
    order = re.search(r"\b[A-Z]\d{4}\b", user)
    if order and "get_order_status" in names:
        return _Message(tool_calls=[_ToolCall("call_1", "get_order_status", {"order_id": order.group(0)})])
    expr = re.search(r"\d[\d\s+\-*/().]*\d", user)
    if expr and "calculate" in names:
        return _Message(tool_calls=[_ToolCall("call_1", "calculate", {"expression": expr.group(0).strip()})])
    return _Message(content="I can look up orders and do arithmetic.")


class _Completions:
    def create(self, model=None, messages=None, tools=None, **kwargs):
        return _Response(_scripted(messages, tools))


class _FakeOpenAI:
    def __init__(self, *args, **kwargs):
        self.chat = types.SimpleNamespace(completions=_Completions())


openai.OpenAI = _FakeOpenAI
