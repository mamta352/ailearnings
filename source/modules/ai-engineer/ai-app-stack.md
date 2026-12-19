---
title: "The Parts of an AI Application and Where Each Fits"
description: "Module 1, section 1: name the five parts of an AI application, see what your code does and what the model does, and run a small app that uses them."
date: "2026-12-13"
slug: "ai-app-stack"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "beginner"
time: "20 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** name the parts of an AI application, say which ones your code controls, and read a small program that wires them together.

**Prerequisites:** basic Python and the command line. No machine learning background.

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted replies, so the structure, calls and parsing are verified. No real model was called, so the example replies are not real model output. Run it with your own key before relying on it.

---

## The problem

"Build an AI app" sounds like one task. It is five, and most bugs come from mixing them up: asking the model to remember a fact it was never given, or blaming the model for a search that returned the wrong passage. Knowing which part owns which job tells you where to look when an answer is wrong.

## The five parts

| Part | What it is | Who does the work |
|---|---|---|
| **Model** | A service that takes text and returns text | The provider |
| **Prompt** | The instructions and question you send | Your code |
| **Retrieval** | Finding the facts the model needs and adding them to the prompt | Your code |
| **Tools** | Functions the model may ask your code to run | Your code runs them, the model asks |
| **Harness** | The loop and limits around the model: retries, step limits, logging, cost caps | Your code |

The model only turns text into text. It has no memory between calls, it cannot look anything up, and it knows nothing about your data unless the prompt contains it. Everything else in the table is code you write.

Later modules go deep on each part: [RAG and retrieval](/paths/ai-engineer/#module-3) is the retrieval part, [Agents and tools](/paths/ai-engineer/#module-4) is the tools part, and [Harness engineering](/paths/ai-engineer/#module-5) is the harness.

## A small app with all the parts

This program answers questions about a store policy. The parts are marked in the code: a retrieval step, a prompt, a model call and a thin harness that logs usage and refuses empty input.

```python
from openai import OpenAI

client = OpenAI()
MODEL = "gpt-4o-mini"

POLICY = {
    "refunds": "Refunds are accepted within 30 days of purchase with a receipt.",
    "shipping": "Standard shipping takes 3 to 5 business days.",
}


def retrieve(question: str) -> list[str]:
    words = question.lower().split()
    return [text for topic, text in POLICY.items() if any(topic.startswith(w.strip("?.,s")) for w in words if len(w) > 3)]


def build_messages(question: str, passages: list[str]) -> list[dict]:
    context = "\n".join(passages) if passages else "(no matching policy found)"
    return [
        {"role": "system", "content": "Answer from the policy text only. If it does not cover the question, say so.\n\nPolicy:\n" + context},
        {"role": "user", "content": question},
    ]


def answer(question: str) -> str:
    if not question.strip():
        raise ValueError("question is empty")
    passages = retrieve(question)
    response = client.chat.completions.create(model=MODEL, messages=build_messages(question, passages))
    print(f"[log] passages={len(passages)} tokens={response.usage.total_tokens}")
    return response.choices[0].message.content


print(answer("Can I get a refund?"))
```

Read it top to bottom with the table next to it. `retrieve` and `build_messages` are your code deciding what the model sees. `client.chat.completions.create` is the only line where the model works. `answer` is a small harness: it rejects bad input and records how many tokens each call used. If the reply is wrong, check in this order: what did `retrieve` return, what did the prompt contain, then what did the model do with it.

## What your code does and what the model does

Your code chooses the facts, the instructions, the limits and what happens with the reply. The model chooses the words. It can sound sure about something it was not given, because it predicts plausible text. That is why the system message above says what to do when the policy is silent, and why a later module teaches you to test that path.

## Common mistakes

- **Expecting the model to know your data.** It sees only what is in the request.
- **Expecting it to remember the last call.** Each call is independent. You send the earlier messages again if you want continuity.
- **Debugging the model first.** Check retrieval and the prompt first. They are your code and easier to inspect.
- **No limits.** A loop or a long prompt with no cap can cost far more than you planned.

## FAQ

**Do I need all five parts?**
No. A summariser needs only a prompt and a model. Add retrieval when the answer depends on your documents, and tools when the model must act or calculate.

**Is the harness a framework?**
No. It is the code around the model call, and in the example it is ten lines. Frameworks package common harness features, but you can write the first version yourself.

**Why show a keyword search instead of embeddings?**
To keep the example small. Module 3 replaces it with embeddings and a vector store.

**Where does fine-tuning fit?**
Fine-tuning changes the model itself, which is a different route from the five parts here. Most applications start with the prompt and retrieval and consider it later.

**Can the model call my code directly?**
No. It returns a request, and your code decides whether to run it. Module 4 builds that loop.

## Key takeaways

- An AI application is a model plus prompt, retrieval, tools and a harness.
- Only the model call is the model. The rest is your code.
- The model has no memory and no access to your data unless the request contains it.
- When an answer is wrong, check retrieval, then the prompt, then the model.

## What to learn next

Next: [Your Python setup](/paths/ai-engineer/python-setup/), a working environment and a safe way to hold your API key.
