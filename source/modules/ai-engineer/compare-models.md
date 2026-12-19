---
title: "Choosing a Model: Run Your Own Comparison"
description: "Module 2, section 3: compare two models on your own test set for accuracy, latency and cost, and learn what public benchmarks can and cannot tell you."
date: "2026-12-13"
slug: "compare-models"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "25 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** compare models on your own task for accuracy, speed and cost, and read a public benchmark without over-trusting it.

**Prerequisites:** [Prompting in practice](/paths/ai-engineer/prompting-in-practice/). The code continues from it, so `evaluate`, `few_shot` and `TICKETS` already exist.

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client with two placeholder model names, so the comparison code is verified. No real model was called, so this lesson makes no claim about how any real model performs. Replace the placeholder names with models you have access to and run it.

---

## The problem

Every few weeks a new model tops a leaderboard. Your application is not the leaderboard. The question that matters is which model is good enough on your inputs at a price and speed you can accept. You can answer that for your task with the test set you already have.

## What public benchmarks tell you

A benchmark is a fixed set of questions with known answers, and a score is the share a model gets right. That makes it useful for a first shortlist. It has limits you should keep in mind:

- It measures the benchmark's task, which may be unlike yours.
- Questions can leak into training data, so a high score may partly reflect memorising.
- Scores reported by a model's maker may use different settings from scores reported by others.
- A single number hides how the model fails.

Use benchmarks to pick two or three models to try, then decide with your own data.

## Compare on your own set

Reuse the tickets from the last section and add what a model choice changes: speed and cost. The model names below are placeholders. Replace them with models you can call.

```python
import time

MODELS = {
    "small-model": {"price_in": 0.5, "price_out": 1.5},
    "large-model": {"price_in": 5.0, "price_out": 15.0},
}  # prices per million tokens: hypothetical. Read real ones from each provider and note the date.


def run_model(model, build_messages):
    started = time.perf_counter()
    correct = tokens_in = tokens_out = 0
    wrong = []
    for ticket, expected in TICKETS:
        response = client.chat.completions.create(
            model=model, messages=build_messages(ticket), response_format={"type": "json_object"}
        )
        got = json.loads(response.choices[0].message.content).get("category")
        tokens_in += response.usage.prompt_tokens
        tokens_out += response.usage.completion_tokens
        if got == expected:
            correct += 1
        else:
            wrong.append((ticket, expected, got))
    seconds = time.perf_counter() - started
    price = MODELS[model]
    cost = (tokens_in * price["price_in"] + tokens_out * price["price_out"]) / 1_000_000
    return {"model": model, "accuracy": correct / len(TICKETS), "seconds": round(seconds, 3),
            "cost_usd": round(cost, 6), "wrong": wrong}


results = [run_model(name, zero_shot) for name in MODELS]
for r in results:
    print(f"{r['model']}: accuracy {r['accuracy']:.2f}, {r['seconds']}s, ${r['cost_usd']:.6f}")
    for ticket, expected, got in r["wrong"]:
        print(f"   wrong: {ticket!r} expected {expected}, got {got}")
```

Three numbers per model, and the failing cases listed. The fake run is instant and the prices are made up, so the speed and cost columns are placeholders here. With real models the time includes network delay, so run each model several times and look at the typical value, not one run.

## Can a better prompt close the gap?

A cheaper model with a better prompt can match a dearer one. Test that before paying more:

```python
cheap_with_examples = run_model("small-model", few_shot)
print("small-model with examples:", cheap_with_examples["accuracy"], f"${cheap_with_examples['cost_usd']:.6f}")
```

Examples add input tokens, so check that the cost is still lower than the larger model. In this fake run the examples fix the small model's mistake. With real models the effect depends on the model and the task, which is why you test.

## Decide with a rule

Write the rule down before you look at the results, so the numbers do not talk you into a choice:

1. The model must reach the accuracy you need on the test set, and miss none of the cases you marked as critical.
2. Among the models that pass, choose the cheapest one that meets your speed limit.
3. Re-run the comparison when you change the prompt, when a new model appears, and when your inputs change.

## Common mistakes

- **Choosing by leaderboard rank.** Rank on someone else's task is weak evidence for yours.
- **A tiny test set.** With six cases, one answer moves the score by 17 points. Use as many as you can label.
- **Comparing different prompts.** Hold the prompt fixed when comparing models, and the model fixed when comparing prompts.
- **Ignoring output tokens.** They are usually priced higher than input.
- **Testing once.** Outputs vary between runs.

## FAQ

**Where can I find model comparisons?**
Provider model pages list context limits and prices, and public leaderboards give a rough ranking. Check the date on anything you read, because models and prices change often.

**Should I always use the cheapest model that passes?**
Usually, but weigh the cost of a wrong answer. If a mistake is expensive, pay for the more accurate model or add a check.

**What about open-weight models I run myself?**
Add them to the same comparison. Their cost is hardware and time, not a per-token price, so measure speed on your own machine.

**How do I judge answers that are not a label?**
Write a checklist of facts the answer must contain, or have people grade a sample. A second model can grade too, but check its grading against answers you graded yourself first.

**How often should I re-run this?**
When you change the prompt, switch models or see new kinds of input. Keep the test set and its scores under version control so you can compare.

## Key takeaways

- A benchmark is a way to shortlist, not a way to decide.
- Compare models on your own labeled set for accuracy, speed and cost.
- Hold everything but one variable fixed.
- Decide with a rule you wrote before seeing the results.
- Re-run the comparison when anything changes.

## What to learn next

Previous: [Prompting in practice](/paths/ai-engineer/prompting-in-practice/). Next module: [RAG and retrieval](/paths/ai-engineer/rag-ingestion/). References: [LLM Evaluation](/blog/llm-evaluation/) and [LLM Benchmarks](/blog/llm-benchmarks/).
