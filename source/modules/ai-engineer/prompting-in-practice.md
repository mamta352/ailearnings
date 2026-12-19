---
title: "Prompting in Practice: Examples, JSON and a Test Set"
description: "Module 2, section 2: build zero-shot, few-shot and step-by-step prompts, get JSON you can parse, and measure a prompt against labeled examples."
date: "2026-12-13"
slug: "prompting-in-practice"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "beginner"
time: "35 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** write zero-shot, few-shot and step-by-step prompts, get replies you can parse as JSON with a retry, and score a prompt on labeled examples.

**Prerequisites:** [Your first API call](/paths/ai-engineer/first-api-call/).

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted replies, so the prompt building, parsing, retry and evaluation code is verified. No real model was called, so this lesson makes no claim about how well any prompt performs on a real model. Run the test set against your own model before relying on a prompt.

---

## The problem

You change a prompt, try two inputs and decide it is better. A week later it fails on an input you did not try. Prompting is closer to programming than to chatting: you write an instruction, you run it on inputs and you check the outputs. This section gives you the three ways to shape a prompt, a way to get machine-readable output, and a way to know whether a change helped.

## Three ways to shape a prompt

- **Zero-shot:** instructions only.
- **Few-shot:** instructions plus a few worked examples, sent as earlier turns of the conversation.
- **Step by step:** ask the model to work through the problem before giving a final line you can read.

```python
from openai import OpenAI

client = OpenAI()
MODEL = "gpt-4o-mini"
CATEGORIES = ["billing", "account", "technical", "feature_request", "other"]

INSTRUCTION = (
    "Classify the support ticket into one of: " + ", ".join(CATEGORIES) + ". "
    'Reply with JSON like {"category": "billing"}.'
)

EXAMPLES = [
    ("I was charged twice this month", "billing"),
    ("Please add dark mode", "feature_request"),
]


def zero_shot(ticket: str) -> list[dict]:
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": ticket}]


def few_shot(ticket: str) -> list[dict]:
    messages = [{"role": "system", "content": INSTRUCTION + " Examples follow as earlier turns."}]
    for text, label in EXAMPLES:
        messages += [{"role": "user", "content": text}, {"role": "assistant", "content": f'{{"category": "{label}"}}'}]
    return messages + [{"role": "user", "content": ticket}]


def step_by_step(question: str) -> list[dict]:
    return [{"role": "user", "content": question + "\n\nThink step by step, then finish with a line that starts with 'Answer:'."}]


print(len(zero_shot("x")), "messages zero-shot,", len(few_shot("x")), "messages few-shot")

reply = client.chat.completions.create(model=MODEL, messages=step_by_step("12 pens cost 3.5 each. What is the total?")).choices[0].message.content
print(reply.split("Answer:")[-1].strip())
```

Examples are the strongest tool for formatting and for borderline cases the instruction does not settle. They also make every request longer, so you pay for them each time. Step-by-step prompting helps with multi-step reasoning, and asking for a final `Answer:` line gives you something simple to parse. Some newer models reason on their own and may not need the instruction, so test with your own model rather than assuming.

## Replies you can parse

Code cannot use "I think this is billing." It needs `{"category": "billing"}`. Ask for JSON, parse it, check it, and on failure tell the model what was wrong and try again, a limited number of times.

```python
import json


def complete_json(messages, allowed, retries=2, model=None):
    messages = list(messages)
    for attempt in range(retries + 1):
        text = client.chat.completions.create(
            model=model or MODEL, messages=messages, response_format={"type": "json_object"}
        ).choices[0].message.content
        try:
            data = json.loads(text)
            if data.get("category") not in allowed:
                raise ValueError(f"category must be one of {allowed}, got {data.get('category')!r}")
            return data
        except (json.JSONDecodeError, ValueError, AttributeError) as exc:
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"That was not valid: {exc}. Reply with only the JSON."}]
    raise RuntimeError(f"no valid reply after {retries + 1} attempts")


print(complete_json(zero_shot("RETRY-TEST ticket"), CATEGORIES))
```

The first attempt in this run returns text that is not JSON, and the second succeeds, so you can see the retry work. The function checks the category against the allowed list as well as the format, because valid JSON can still hold a wrong value. If every attempt fails it raises an error instead of returning something half right. Some providers also offer a stricter structured output feature, so check your provider's documentation for it.

## Test the prompt, not your eyes

A test set is a list of inputs with the answer you expect. Start with a handful and grow it each time you find a failure.

```python
TICKETS = [
    ("I was charged twice this month", "billing"),
    ("I cannot log in after resetting my password", "account"),
    ("The export button does nothing", "technical"),
    ("Please add dark mode", "feature_request"),
    ("Great product, thanks", "other"),
    ("Why was my card billed after I cancelled?", "billing"),
]


def evaluate(build_messages, model=MODEL):
    correct = 0
    for ticket, expected in TICKETS:
        got = complete_json(build_messages(ticket), CATEGORIES, model=model)["category"]
        if got == expected:
            correct += 1
        else:
            print(f"  wrong: {ticket!r} expected {expected}, got {got}")
    return correct / len(TICKETS)


print("zero-shot:", evaluate(zero_shot, "small-model"))
print("few-shot:", evaluate(few_shot, "small-model"))
```

The numbers only mean something when you compare two prompts on the same set. The model name `small-model` is a placeholder for a weaker model. In this run the fake version gets the last ticket wrong with the zero-shot prompt and right with examples, so you can see how a failure is reported. With a real model the failures will be different, and finding them is the point. Read each wrong answer: it tells you whether the instruction, the examples or the labels need to change.

## Exercise

1. Write 20 tickets of your own with the category you expect. Include tricky ones, such as a ticket that mentions two topics.
2. Score the zero-shot prompt and write down the number and the wrong cases.
3. Add two examples that cover the wrong cases and score again.
4. Check that the cases that passed before still pass.

**Check yourself:** you should be able to point at the exact tickets that changed from wrong to right, and confirm none changed from right to wrong.

## Common mistakes

- **Judging a prompt by two examples.** Use a set and compare scores.
- **Examples that all look alike.** The model may copy their pattern. Vary them and include a hard case.
- **Trusting JSON because it parses.** Validate the values too.
- **Retrying forever.** Cap the attempts and raise an error.
- **Changing the prompt and the model at once.** You will not know which helped.

## FAQ

**How many examples should I give?**
Start with two to five and add the ones that fix real failures. More examples cost more on every request.

**Does step-by-step always help?**
No. It helps on multi-step problems and adds length and cost to simple ones. Test it on your own cases.

**Should the system message or the user message hold the instructions?**
Put standing rules in the system message and the specific input in the user message. Check which works better for your model on your test set.

**Why use temperature 0 for classification?**
A lower temperature makes the output more stable, which makes the test scores easier to compare. [Section 1](/paths/ai-engineer/llm-mechanics/) shows what it changes.

**Where do I learn more techniques?**
[Prompt Engineering Techniques](/blog/prompt-engineering-techniques/), [Few-Shot vs Zero-Shot Prompting](/blog/few-shot-prompting-explained/) and [Chain-of-Thought Prompting](/blog/chain-of-thought-prompting/).

## Key takeaways

- Zero-shot is instructions, few-shot adds examples, step-by-step asks for reasoning.
- Ask for JSON, parse it, validate the values and retry a limited number of times.
- Measure prompts on a labeled set and compare scores, not impressions.
- Read every wrong answer and change one thing at a time.

## What to learn next

Previous: [How an LLM works](/paths/ai-engineer/llm-mechanics/). Next: [Comparing models](/paths/ai-engineer/compare-models/).
