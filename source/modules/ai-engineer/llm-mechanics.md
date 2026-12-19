---
title: "How an LLM Works: Tokens, Probabilities, Attention"
description: "Module 2, section 1: build a toy tokenizer, turn scores into next-token probabilities with temperature, and compute attention in a few lines of NumPy."
date: "2026-12-13"
slug: "llm-mechanics"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "beginner"
time: "30 min"
stack: ["Python", "NumPy"]
---

**After this section you can** explain what a token is, what temperature and top-p change, and what attention computes, because you will have run a small version of each.

**Prerequisites:** basic Python. [Module 1](/paths/ai-engineer/#module-1) helps but is not required.

**Tested with:** Python 3.13 and NumPy 2.4.6, run on 2026-12-13. Every block here is a simplified teaching model written for this lesson. It is not any provider's tokenizer or any real model, so the numbers show how the ideas work, not how a particular product behaves.

---

## The problem

A model call looks like magic until you know three things. Text is cut into pieces called tokens before the model sees it. The model does not choose a word: it produces a score for every possible next token, and a sampling rule turns the scores into one choice. And each token looks at the other tokens through a calculation called attention. Each of these is small enough to run yourself.

## Tokens

A model works on a fixed vocabulary of pieces, not on letters or whole words. Common words tend to be one piece, and rare words are split into several. One popular way to build the vocabulary is byte pair encoding: start with single characters, then repeatedly merge the pair that appears most often. This toy version learns merges from a tiny text.

```python
from collections import Counter


def learn_merges(text: str, count: int) -> list[tuple[str, str]]:
    words = [list(word) + ["_"] for word in text.split()]
    merges = []
    for _ in range(count):
        pairs = Counter(pair for word in words for pair in zip(word, word[1:]))
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        for word in words:
            i = 0
            while i < len(word) - 1:
                if (word[i], word[i + 1]) == best:
                    word[i:i + 2] = ["".join(best)]
                else:
                    i += 1
    return merges


def tokenize(word: str, merges: list[tuple[str, str]]) -> list[str]:
    pieces = list(word) + ["_"]
    for a, b in merges:
        i = 0
        while i < len(pieces) - 1:
            if (pieces[i], pieces[i + 1]) == (a, b):
                pieces[i:i + 2] = [a + b]
            else:
                i += 1
    return pieces


corpus = "low lower lowest newer newest wider widest low low newer"
merges = learn_merges(corpus, 12)
for word in ["low", "lowest", "newest", "lowering"]:
    print(word, "->", tokenize(word, merges))
```

Words seen often in the text end up as one or two pieces. `lowering` never appeared, so it falls back to smaller pieces. That is the same reason a rare name or a word in another language costs more tokens than a common English word. Real tokenizers are trained on far more text and differ between providers, so use your provider's tokenizer tool to count tokens for a real request.

## From scores to a choice

For each position the model outputs one score per vocabulary token, called a logit. A function called softmax turns the scores into probabilities that add up to 1. **Temperature** divides the scores before softmax: below 1 it sharpens the distribution, above 1 it flattens it.

```python
import math
import random

tokens = ["Paris", "Lyon", "France", "London", "banana"]
logits = [4.0, 2.0, 1.5, 1.0, -2.0]


def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    top = max(scaled)
    exps = [math.exp(s - top) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


for t in (0.5, 1.0, 2.0):
    probs = softmax(logits, t)
    print(f"temperature {t}: " + ", ".join(f"{tok} {p:.2f}" for tok, p in zip(tokens, probs)))
    assert abs(sum(probs) - 1) < 1e-9

assert softmax(logits, 0.5)[0] > softmax(logits, 1.0)[0] > softmax(logits, 2.0)[0]
```

At temperature 0.5 almost all the probability sits on `Paris`. At 2.0 the unlikely tokens get a real share. This is why a low temperature suits extraction and classification, where you want the same answer each time, and a higher one suits brainstorming.

**Top-p** sampling adds a second rule: keep only the most likely tokens whose probabilities add up to p, then choose among them.

```python
def sample(tokens, logits, temperature=1.0, top_p=1.0, rng=None):
    rng = rng or random.Random(0)
    probs = softmax(logits, temperature)
    ranked = sorted(zip(tokens, probs), key=lambda pair: pair[1], reverse=True)
    kept, running = [], 0.0
    for tok, p in ranked:
        kept.append((tok, p))
        running += p
        if running >= top_p:
            break
    total = sum(p for _, p in kept)
    return rng.choices([t for t, _ in kept], weights=[p / total for _, p in kept])[0]


rng = random.Random(42)
print("top_p 0.5:", Counter(sample(tokens, logits, 1.0, 0.5, rng) for _ in range(200)))
print("top_p 1.0:", Counter(sample(tokens, logits, 1.0, 1.0, rng) for _ in range(200)))
```

With `top_p` at 0.5 only the single most likely token survives here, so the result never varies. With 1.0 every token can appear, including `banana`, though rarely. Providers expose temperature and often top-p as request settings. Changing one is usually enough, so avoid tuning both at once.

## Attention

Inside the model, each token needs information from the others: in "the dog chased the cat because it was fast", what does "it" refer to? Attention gives each token a weighted mix of the other tokens. The weights come from comparing a **query** from the current token with a **key** from each other token, and the mix is taken from their **values**.

```python
import numpy as np

rng = np.random.default_rng(0)
n_tokens, d = 4, 8
x = rng.normal(size=(n_tokens, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))

Q, K, V = x @ Wq, x @ Wk, x @ Wv
scores = Q @ K.T / np.sqrt(d)

causal = np.triu(np.ones((n_tokens, n_tokens), dtype=bool), k=1)
scores = np.where(causal, -np.inf, scores)

weights = np.exp(scores - scores.max(axis=1, keepdims=True))
weights /= weights.sum(axis=1, keepdims=True)
output = weights @ V

print(np.round(weights, 2))
assert np.allclose(weights.sum(axis=1), 1)
assert np.allclose(np.triu(weights, k=1), 0)
print("output shape:", output.shape)
```

Each row of `weights` shows how much one token draws from the tokens at or before it, and each row adds up to 1. The mask on the upper triangle sets the weights for later tokens to zero. A model that writes text one token at a time must not look at tokens it has not written yet, and the mask enforces that. The random matrices here are untrained, so the weights mean nothing. In a real model they are learned, and there are many attention heads and layers stacked together.

## Common mistakes

- **Treating tokens as words.** A word can be several tokens, and cost and limits count tokens.
- **Expecting temperature 0 to be perfectly repeatable.** It makes output more stable, but your provider does not necessarily promise identical results every time.
- **Changing temperature and top-p together.** You cannot tell which one caused the change.
- **Assuming the model reads the whole prompt equally.** Attention weights vary, and long prompts can dilute the detail you care about.

## FAQ

**Is the model predicting the next word?**
Close: it predicts the next token, and a long answer is produced by repeating that step.

**Why do models sometimes state false things confidently?**
The sampling step picks likely text, not verified facts. A fluent wrong answer can have a high probability. That is why later modules add retrieval and tests.

**What is a context window?**
The maximum number of tokens the model can take in one request, including your prompt and its reply. The limit differs between models, so read it from your provider's model page.

**Is the toy tokenizer how real ones work?**
The merge idea is the same for byte pair encoding, but real tokenizers use far more text, work on bytes and have thousands of merges. Treat the toy as an explanation.

**Do I need to understand attention to build apps?**
Not to call an API. It helps you understand why long prompts cost more, why order matters and why small wording changes can change an answer.

**Where are the deeper treatments?**
[How LLMs Work](/blog/how-llms-work/), [Transformer Architecture Explained](/blog/transformer-architecture-explained/) and [Attention Mechanism Explained](/blog/attention-mechanism-explained/).

## Key takeaways

- Text becomes tokens, and cost and limits are counted in tokens.
- The model scores every possible next token, and a sampling rule picks one.
- Lower temperature concentrates probability. Top-p cuts off the unlikely tail.
- Attention mixes information from earlier tokens, and a mask stops it looking ahead.

## What to learn next

Next: [Prompting in practice](/paths/ai-engineer/prompting-in-practice/), where you test prompts against a labeled set.
