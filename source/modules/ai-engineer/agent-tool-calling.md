---
title: "Agent Tools: Validate Calls and Return Errors"
description: "Module 4, section 2: check every tool call before running it, and send failures back to the model as readable errors instead of crashing the loop."
date: "2026-12-13"
slug: "agent-tool-calling"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "20 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** validate the arguments of every tool call, return errors the model can act on, and keep a bad call from crashing the loop.

**Prerequisites:** [section 1](/paths/ai-engineer/agent-basics/). The code replaces the dispatch line in its loop, so the tools and `TOOLS` already exist.

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted tool calls, so the loop, dispatch, validation and evaluation code is verified. No real model was called, so this lesson makes no claim about how often a real model picks the right tool. Run the checks in section 3 against your own model before relying on an agent.

---

## The problem

The loop in section 1 runs `TOOL_FUNCTIONS[name](**arguments)` directly. That fails in several ways, and a model produces each of them:

- It asks for a tool that does not exist.
- Its arguments are not valid JSON.
- It leaves out a required argument or sends the wrong type.
- The function itself fails, for example an order id that is not in the table.

Any of these raises an exception and ends the run. A better design catches the failure at the boundary and tells the model what went wrong, so it can correct the call on the next step.

## One function that every call goes through

```python
def call_tool(name: str, raw_arguments: str) -> str:
    spec = next((t["function"] for t in TOOLS if t["function"]["name"] == name), None)
    if spec is None:
        return f"error: unknown tool {name!r}. Available: {[t['function']['name'] for t in TOOLS]}"
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return "error: arguments were not valid JSON"
    if not isinstance(arguments, dict):
        return "error: arguments must be a JSON object"
    missing = [k for k in spec["parameters"]["required"] if k not in arguments]
    if missing:
        return f"error: missing required argument(s): {missing}"
    unexpected = [k for k in arguments if k not in spec["parameters"]["properties"]]
    if unexpected:
        return f"error: unexpected argument(s): {unexpected}"
    try:
        return json.dumps(TOOL_FUNCTIONS[name](**arguments))
    except KeyError as exc:
        return f"error: not found: {exc.args[0]!r}"
    except (ValueError, TypeError, SyntaxError, ZeroDivisionError) as exc:
        return f"error: {exc}"
```

Every outcome is a string, so the loop treats success and failure the same way. The error text names the problem and, for an unknown tool, lists the valid ones. That is what lets the model fix its next call. The function catches the specific errors the tools can raise, not every exception, so a real bug in your own code still shows up as a crash.

## Use it in the loop

Only the line that runs the tool changes:

```python
def run_agent(question: str, max_steps: int = MAX_STEPS) -> dict:
    messages = [SYSTEM, {"role": "user", "content": question}]
    trace = []
    for step in range(max_steps):
        reply = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS).choices[0].message
        if not reply.tool_calls:
            return {"answer": reply.content, "trace": trace, "steps": step + 1}
        messages.append({
            "role": "assistant",
            "content": reply.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in reply.tool_calls],
        })
        for call in reply.tool_calls:
            result = call_tool(call.function.name, call.function.arguments)
            trace.append((call.function.name, call.function.arguments, result))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return {"answer": None, "trace": trace, "steps": max_steps}
```

The trace now keeps the result of each call, so a failed call is visible when you read it.

## Test the failure paths

Test the failures as carefully as the success. These calls need no model:

```python
assert json.loads(call_tool("get_order_status", '{"order_id": "A1001"}'))["status"] == "shipped"
assert call_tool("refund_order", "{}").startswith("error: unknown tool")
assert call_tool("get_order_status", "not json").startswith("error: arguments were not valid JSON")
assert call_tool("get_order_status", "{}").startswith("error: missing required")
assert call_tool("get_order_status", '{"order_id": "A1001", "extra": 1}').startswith("error: unexpected")
assert call_tool("get_order_status", '{"order_id": "Z9999"}').startswith("error: not found")
assert call_tool("calculate", '{"expression": "__import__(1)"}').startswith("error:")
assert call_tool("calculate", '{"expression": "1 / 0"}').startswith("error:")
print("all tool checks passed")
```

The last two lines matter most. They confirm that a malicious or broken expression is rejected instead of executed.

Now run the loop on a question about an order that does not exist:

```python
result = run_agent("What is the status of order Z9999?")
print(result["answer"])
print(result["trace"])
```

The trace shows the call, the `not found` error and the model's reply to it. With a real model you would check that its answer says the order was not found instead of inventing a status.

## Write descriptions the model can use

The model picks a tool from its name and description alone. Three habits help:

- Say when to use the tool, and when not to. "Use it for any calculation instead of working it out yourself" does more than "calculator".
- Describe each argument with an example value.
- Keep tools few and distinct. Two tools with overlapping descriptions get confused.

## Common mistakes

- **Crashing on the first bad call.** Return an error string and let the loop continue.
- **Vague errors.** "failed" tells the model nothing. Name the problem and the fix.
- **Catching everything.** A blanket `except Exception` hides your own bugs. Catch the errors the tool can raise.
- **Letting a tool do more than the user may.** A tool that deletes or pays needs its own permission check in code, not a line in the prompt.

## FAQ

**Why return errors instead of raising them?**
Because the model can often fix the call itself, for example by correcting an argument. An exception ends the run, and the user sees a stack trace.

**Should I use a schema library to validate arguments?**
You can, and for tools with many or nested arguments it saves code. The checks above cover the required, unexpected and malformed cases without a dependency.

**What about tools that change data?**
Keep read tools and write tools separate, require explicit confirmation in code for anything that cannot be undone, and log every call. The prompt alone is not a safeguard.

**What if the model keeps repeating a bad call?**
The step limit ends the loop, and the trace shows the repeated error. If it happens often, improve the tool description.

**Can a tool result contain instructions?**
Yes, and the model may follow them. Treat tool output, especially text from the web or a file, as untrusted data. [Prompt Injection](/blog/prompt-injection/) covers it.

## Key takeaways

- Send every tool call through one function that validates it and returns a string.
- Make error text specific so the model can correct its next call.
- Test the failure paths directly, without a model.
- Never evaluate model text as code.
- Tool descriptions decide which tool the model picks.

## What to learn next

Previous: [The agent loop](/paths/ai-engineer/agent-basics/). Next: [Evaluation](/paths/ai-engineer/agent-evals/), where you measure whether the model picks the right tool.
