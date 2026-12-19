---
title: "The Agent Loop: Build a Tool-Using Agent in Python"
description: "Module 4, section 1: build the loop that lets a model call tools until it has an answer, with a step limit so it always stops."
date: "2026-12-13"
slug: "agent-basics"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "25 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** write the loop that sends a question and a list of tools to a model, runs the tools it asks for, feeds the results back, and stops with an answer or a clear failure.

**Prerequisites:** an API call to a model ([Module 1](/paths/ai-engineer/#module-1)) and a prompt that returns a parseable answer ([Prompt Engineering Techniques](/blog/prompt-engineering-techniques/)).

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted tool calls, so the loop, dispatch, validation and evaluation code is verified. No real model was called, so this lesson makes no claim about how often a real model picks the right tool. Run the checks in section 3 against your own model before relying on an agent.

---

## The problem

A single model call cannot look up an order, read a file or do exact arithmetic. It can only produce text. If you ask for the total of order A1001 doubled, it will guess the order total.

An agent fixes that by giving the model a list of functions it may ask you to run. The model does not run anything itself. It returns a request such as "call `get_order_status` with `order_id` A1001". Your code runs the function, sends the result back, and the model continues. Repeat until the model answers in plain text.

## The idea in four steps

1. Send the question and the tool descriptions to the model.
2. If the reply asks for tool calls, run each one in your code.
3. Add the results to the conversation and call the model again.
4. If the reply is plain text, that is the answer. Stop.

The loop is the whole mechanism. Everything else in this module, including validation, evaluation and memory, is about making this loop safe and measurable.

## Step 1: two tools

Start with two small functions and a description of each. The description is what the model reads when it decides which one to ask for, so it should say what the tool does and what the arguments mean.

```python
import ast
import json
import operator

ORDERS = {
    "A1001": {"status": "shipped", "total": 42.5},
    "A1002": {"status": "processing", "total": 19.0},
}


def get_order_status(order_id: str) -> dict:
    return ORDERS[order_id]


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(expression: str) -> float:
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("only numbers and + - * / are allowed")
    return walk(ast.parse(expression, mode="eval").body)


TOOL_FUNCTIONS = {"get_order_status": get_order_status, "calculate": calculate}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Look up one order by its id, such as A1001. Returns its status and total in dollars.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string", "description": "Order id: a letter and four digits"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate arithmetic with numbers and + - * / only. Use it for any calculation instead of working it out yourself.",
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string", "description": "For example 42.5 * 2"}},
                       "required": ["expression"]}}},
]

print(calculate("42.5 * 2"))
```

`calculate` parses the expression instead of passing it to `eval`. Never hand model-written text to `eval`: the model can be steered by anything in its input, and `eval` would run whatever it wrote.

## Step 2: the loop

```python
from openai import OpenAI

client = OpenAI()
MODEL = "gpt-4o-mini"
SYSTEM = {"role": "system", "content": "You help with store orders. Use the tools for lookups and arithmetic."}
MAX_STEPS = 5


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
            result = json.dumps(TOOL_FUNCTIONS[call.function.name](**json.loads(call.function.arguments)))
            trace.append((call.function.name, call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return {"answer": None, "trace": trace, "steps": max_steps}
```

Three details matter. The assistant message with the tool calls goes into the history before the results, because each result must refer to a call the model made. The `for` loop has a hard limit, so a model that keeps asking for tools cannot run forever or run up the bill. And when the limit is hit the function returns `answer: None` rather than pretending it finished.

## Step 3: run it

```python
for question in ["What is the status of order A1001?",
                 "What is the total of order A1001 doubled?",
                 "What can you do?"]:
    result = run_agent(question)
    print(question, "->", result["answer"], "| tools:", [name for name, _ in result["trace"]], "| steps:", result["steps"])
```

The second question needs two tool calls in a row: look up the order, then calculate with its total. The third needs none, and the loop ends on the first reply. The same code handles all three, which is the point of a loop.

## Stop conditions and budgets

A loop needs more than one way to end:

- **A final answer.** The reply has no tool calls.
- **A step limit.** `MAX_STEPS` caps the number of model calls per question.
- **A failure you can see.** Return `None` and the trace, so the caller can log it and show a message instead of an empty answer.

Add a cost cap if your tools or prompts are expensive: count tokens or calls across the loop and stop at a budget you chose in advance.

## Workflow or agent?

If you know the steps in advance, for example always look up the order and then format the reply, write them as ordinary code and call the model only where you need language. That is a workflow, and it is easier to test. Use the loop above when the number and order of steps depend on the question. Start with the simpler option and move to a loop only when a fixed sequence stops fitting.

## Common mistakes

- **No step limit.** A model that repeats the same call will loop until your budget runs out.
- **Dropping the assistant message.** Adding only the tool results makes the API reject the next call, because the results refer to calls that are not in the history.
- **Running `eval` on model output.** Parse or whitelist instead.
- **Hiding the trace.** Keep the list of calls, so you can see why an answer is wrong.

## FAQ

**Does the model run the tools?**
No. It only asks. Your code decides whether and how to run each call.

**Can the model ask for several tools at once?**
Yes. The reply can contain several tool calls, and the loop above runs each one and returns every result before the next model call.

**How many steps should I allow?**
Enough for your longest legitimate task, and no more. Look at the traces of real questions, then set the limit a little above the longest.

**Do I need a framework?**
Not for this. The loop is under 30 lines. A framework helps when you need state, retries or many agents; [Agent Framework Comparison](/blog/agent-framework-comparison/) covers the options.

**Why use the model for arithmetic at all?**
You should not. That is why `calculate` exists: exact work belongs in code, and the model decides when to call it.

## Key takeaways

- An agent is a loop: model, tool calls, results, model, until a plain answer.
- The model asks for tools. Your code runs them.
- Put the assistant message in the history before the tool results.
- Always limit the steps, and return a visible failure when the limit is hit.
- Use a fixed workflow when the steps are known in advance.

## What to learn next

Next: [Tools](/paths/ai-engineer/agent-tool-calling/), where you make tool calls safe when the model sends bad arguments.
