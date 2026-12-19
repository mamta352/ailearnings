---
title: "Your First Model API Call: Messages, Streaming and Cost"
description: "Module 1, section 3: call a model, read the reply and token usage, keep a conversation, stream the output and estimate what a request costs."
date: "2026-12-13"
slug: "first-api-call"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "beginner"
time: "25 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** call a chat model from Python, read the reply and its token usage, keep a conversation going, stream the output and estimate the cost of a request.

**Prerequisites:** the environment and key from [section 2](/paths/ai-engineer/python-setup/).

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted replies, so the structure, calls and parsing are verified. No real model was called, so the example replies are not real model output. Run it with your own key before relying on it.

---

## The problem

You can use a chat window without writing code, but an application has to send the request, read the reply, handle the cost and decide what to do when something is slow or fails. This section covers the request and response shape you will reuse in every later module.

## Step 1: one call

```python
from openai import OpenAI

client = OpenAI()
MODEL = "gpt-4o-mini"

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful assistant. Answer in one sentence."},
        {"role": "user", "content": "What does retrieval do in a RAG system?"},
    ],
)

print(response.choices[0].message.content)
print("finish reason:", response.choices[0].finish_reason)
print("tokens:", response.usage.prompt_tokens, "in,", response.usage.completion_tokens, "out")
```

The request is a list of messages. The **system** message sets the rules, the **user** message is the question. The reply is in `choices[0].message.content`. Two more fields are worth reading on every call. `finish_reason` tells you why the model stopped: `stop` means it finished normally, and `length` means it hit the output limit and the text is cut off. `usage` tells you how many tokens went in and came out, which is what you pay for.

## Step 2: keep a conversation

The model keeps nothing between calls. To continue a conversation, send the earlier messages again, with the model's reply added as an `assistant` message:

```python
history = [{"role": "system", "content": "You are a helpful assistant. Answer in one sentence."}]


def chat(user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    reply = client.chat.completions.create(model=MODEL, messages=history).choices[0].message.content
    history.append({"role": "assistant", "content": reply})
    return reply


print(chat("What is your refund window?"))
print(chat("And how do I start one?"))
print("messages sent on the second call:", len(history) - 1)
```

Each call sends the whole history, so a long conversation costs more per turn and eventually does not fit. Later lessons cover trimming and summarising it.

## Step 3: stream the reply

Waiting for the full reply can feel slow. With `stream=True` the SDK returns pieces as they are generated, so you can show text immediately:

```python
parts = []
for chunk in client.chat.completions.create(model=MODEL, messages=history, stream=True):
    piece = chunk.choices[0].delta.content
    if piece:
        parts.append(piece)
        print(piece, end="", flush=True)
print()
print("characters received:", len("".join(parts)))
```

Collect the pieces as you print them if you also need the full text afterwards. The last chunk carries no text, so check for `None` before using it.

## Step 4: tokens and cost

Models read and write **tokens**, which are pieces of words. A short English word is often one token, and a long or unusual word may be several. Providers charge per token, usually at different rates for input and output, and the rates change. This function turns usage into a cost using prices you supply:

```python
def estimate_cost(usage, price_in_per_million: float, price_out_per_million: float) -> float:
    return (usage.prompt_tokens * price_in_per_million + usage.completion_tokens * price_out_per_million) / 1_000_000


# Hypothetical prices for illustration only. Read the real ones from your provider's pricing page.
cost = estimate_cost(response.usage, price_in_per_million=2.00, price_out_per_million=8.00)
print(f"estimated cost of the first call: ${cost:.6f}")
print(f"for 10,000 such calls: ${cost * 10_000:.2f}")
```

The prices above are made up so the arithmetic is visible. Look up the current price of the model you use, put it in your code as named constants, and note the date you read it. Then multiply a single request by the number of requests you expect. Three habits keep cost under control: send only the context the model needs, cap the output length, and log the usage of every call.

## Step 5: handle failure

A call can fail: a bad key, a rate limit, a timeout. Catch the SDK's errors at the boundary and show a message you wrote, instead of a stack trace:

```python
import openai


def safe_chat(user_text: str) -> str:
    try:
        return chat(user_text)
    except openai.OpenAIError as exc:
        return f"The model could not answer right now ({type(exc).__name__}). Please try again."


print(safe_chat("Is shipping free?"))
```

`OpenAIError` is the base class of the SDK's exceptions, so this catches all of them without hiding errors from your own code. For production you would also set a timeout and retry the failures that are worth retrying. [OpenAI API Complete Guide](/blog/openai-api-complete-guide/) covers those options.

## Common mistakes

- **Assuming the model remembers.** Send the history or the model has no context.
- **Ignoring `finish_reason`.** A value of `length` means the answer was cut off.
- **Not logging usage.** You cannot control cost you cannot see.
- **Hard-coding prices.** They change. Keep them in one named place with the date you checked.
- **Letting the history grow forever.** Every turn resends all of it.

## FAQ

**What is a token?**
A piece of text the model reads or writes, often a word or part of one. Providers count and charge in tokens. Your provider has a tokenizer tool that shows how a given text is split.

**What does temperature do?**
It controls how much the output varies. A low value gives more repeatable answers and a higher one more varied answers. Set it low for tasks like extraction and classification.

**Why does the same question give different answers?**
Models sample their output, so wording can differ between calls unless you lower the temperature, and even then it is not guaranteed to be identical.

**Which model should I pick?**
Start with a small, cheap model and test it on your own questions. Move up only if it fails them. [Module 2](/paths/ai-engineer/#module-2) covers how to compare models.

**Is streaming more expensive?**
The tokens are the same. Streaming changes when you receive them, not how many there are.

**Can I use a model other than OpenAI?**
Yes. The message format here is common, but each provider has its own SDK details, so check its documentation before you copy code.

## Key takeaways

- A call is a list of messages in and a reply plus usage out.
- The model has no memory. Resend the history to continue.
- Read `finish_reason` and `usage` on every call.
- Stream when users wait on the output.
- Estimate cost from token counts and prices you looked up, and recheck the prices.

## What to learn next

Previous: [Python setup](/paths/ai-engineer/python-setup/). Next module: [LLM fundamentals](/paths/ai-engineer/#module-2) (lesson planned). Project for this module: [AI Chatbot](/projects/ai-chatbot-python/). Reference: [OpenAI API Complete Guide](/blog/openai-api-complete-guide/) and [Python for AI: Complete Guide](/blog/roadmap-guides/python-for-ai-complete-guide/).
