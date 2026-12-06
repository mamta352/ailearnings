---
title: "Run Qwen 4 Locally: Qwen4-35B-A3B Setup Guide (2026)"
description: "Run Qwen4-35B-A3B locally with llama.cpp or vLLM, control reasoning effort, and see why a 3B-active MoE model needs 33 GB at 4-bit."
date: "2026-12-06"
updatedAt: "2026-12-06"
slug: "run-qwen-4-locally"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "11 min"
stack: ["Qwen 4", "llama.cpp", "vLLM", "OpenAI SDK", "Python"]
keywords: ["run qwen 4 locally", "qwen4-35b-a3b", "qwen 4 llama.cpp", "qwen 4 gguf", "qwen 4 reasoning effort", "qwen 4 vllm", "qwen 4 hardware requirements", "mixture of experts active parameters"]
sources: ["https://huggingface.co/blog/qwen4", "https://huggingface.co/Qwen/Qwen4-35B-A3B/", "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main"]
---

# Run Qwen 4 Locally: Qwen4-35B-A3B Setup Guide

"3B active parameters" sounds like a model that fits on a laptop. It does not, at least not the way most people expect. The 4-bit build of Qwen4-35B-A3B is about 33 GB of files, ten times what a 3B dense model would need. The model is fast for its quality, but that speed comes from how mixture-of-experts models compute, not from how much memory they use.

This guide shows how to run the new Qwen 4 model on your own hardware with llama.cpp or vLLM, how to call it from Python, how to set its reasoning effort, and how to reason about the memory it really needs before you download anything.

---

## What Changed

On December 4, 2026, Hugging Face published [Welcome Qwen 4](https://huggingface.co/blog/qwen4), announcing **Qwen4-35B-A3B**, an open-weight model from the Qwen team. According to the [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B/):

- **License:** Apache-2.0.
- **Input:** text, images and video (video sampled at 2 frames per second by default). Output is text.
- **Context window:** 1,048,576 tokens natively.
- **Architecture:** a mixture-of-experts (MoE) model with 256 experts, of which 8 routed experts plus 1 shared expert are active per token, across 40 layers.
- **Reasoning control:** a `reasoning_effort` setting with the values `"xhigh"`, `"high"` (default), `"low"` and `"off"`.

The blog post says the model is "comparable to the much larger Qwen 3.8 Flash Next, or even better in some tasks". The benchmark tables in both the blog and the model card are images, so this guide does not quote individual scores. Check them on the model card and, more importantly, test on your own tasks.

**A note on the parameter count.** The two official pages describe the size differently. The blog says about 35B main parameters, about 3.8B active per token, about 20.5B of per-layer n-gram embeddings, and about 56B in total. The model card says 35B with 3B activated, plus 20B of n-gram embedding and 2B for the multi-token prediction (MTP) layer. Either way, the total is well above 35B, and that total is what you store.

---

## First Principles: Active Parameters vs Total Parameters

To plan hardware for any MoE model, separate two numbers.

**Total parameters decide memory.** Every expert must be loaded, because the router can pick any of them for the next token. If you cannot hold all the weights in fast memory, the runtime has to fetch them from somewhere slower, and generation slows down sharply.

**Active parameters decide compute per token.** For each token, a small router network picks a few experts in each MoE layer. Only those experts do the matrix multiplications. With 8 routed plus 1 shared out of 256 experts, most of the expert weights sit idle for any single token.

That is why an MoE model with a small active count can generate text at speeds close to a small dense model while answering more like a large one. It is also why "A3B" in the name tells you nothing about how much RAM you need.

| Question | Which number answers it |
|---|---|
| Will the weights fit in my GPU or unified memory? | Total parameters, times bytes per parameter at your quantization |
| How many tokens per second can I expect? | Active parameters (plus memory bandwidth) |
| How much extra memory does a long prompt need? | Context length (KV cache), on top of the weights |

### The arithmetic, applied

The [GGUF repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) lists the Q4_K_M build as three files totalling about 33 GB, and Q8_0 at roughly 49 GB. Neither the blog nor the model card states a RAM or VRAM requirement, so treat the file size as a floor: you need room for the weights, plus the KV cache for your context, plus your operating system and other apps. A 1M-token window is the model limit, not something a typical local machine can hold in KV cache; start with a few thousand tokens of context and raise it while watching memory.

If quantization levels like Q4_K_M and Q8_0 are new to you, read [LLM quantization explained](/blog/llm-quantization/) and our guide to [GGUF models](/blog/gguf-models/) first.

---

## Option 1: Run It with llama.cpp

The blog shows these llama.cpp commands. Start an interactive chat in the terminal:

```bash
llama cli -hf ggml-org/Qwen4-35B-A3B-GGUF:Q6_K
```

Or start a local server:

```bash
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q6_K
```

The `-hf` flag downloads the named quantization from the Hugging Face repository. Two caveats from the sources:

- The blog names a Q6_K build, but the GGUF file listing we read showed Q2_K, Q4_K, Q4_K_M and Q8_0, not Q6_K. If the Q6_K command fails to find a file, use a quantization that is listed, such as `Q4_K_M`.
- The GGUF repository page describes `llama serve` as "a local OpenAI-compatible server with a web UI". Its example agent configurations point at `http://localhost:9931/v1`. The blog itself does not state the port, so read the address the server prints when it starts.

### Faster generation with MTP speculative decoding

Qwen4-35B-A3B ships with a multi-token prediction layer, which can act as a built-in draft model: it guesses several next tokens cheaply, and the main model verifies them in one pass. The blog shows this command:

```bash
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --spec-type draft-mtp --spec-draft-n-max 3
```

The blog reports a 22% generation speed-up with this setting on an Apple Silicon M5 with the Q4 quantization and 3 draft tokens. That is one measurement on one machine. Your speed-up depends on your hardware and on how predictable your outputs are; code and structured output tend to be easier to draft than open-ended prose.

---

## Option 2: Serve It with vLLM or SGLang

If you have a data-center GPU, the blog lists container images `vllm/vllm-openai:qwen4` and `lmsysorg/sglang:qwen4`, and links a [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) and an [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) with the full launch commands. Follow those pages for flags rather than guessing them.

The blog reports these throughput numbers for the BF16 weights on one NVIDIA H200 141GB:

| Engine | Single request | 64 concurrent requests |
|---|---|---|
| vLLM | ~330 tokens/s, ~90 ms to first token | ~2,660 output tokens/s |
| SGLang | ~260 tokens/s, ~80 ms to first token | ~2,180 output tokens/s |

These numbers show the MoE trade-off in practice: the full BF16 model needs a 141GB GPU to hold, but once loaded, each request moves fast because only a small slice of the weights does work per token. For a broader comparison of serving engines, see [run LLMs locally](/blog/run-llms-locally/).

---

## Call It from Python

Both llama.cpp and vLLM expose an OpenAI-compatible API, so you can use the `openai` Python SDK. The model card uses this pattern: set `OPENAI_BASE_URL` to your local server (its example uses `http://localhost:8000/v1`) and `OPENAI_API_KEY` to `EMPTY`, then pass Qwen-specific options through `extra_body`.

The script below asks the server which model it serves instead of hard-coding a name, because llama.cpp and vLLM may report different IDs. It also uses the model card's recommended sampling settings, which differ between thinking and non-thinking mode.

```python
# Install: pip install -U openai
# Versions: the Qwen sources do not pin a version. Record the one you test with (pip show openai).
# Start a server first (llama serve or vLLM), then:
#   export OPENAI_BASE_URL="http://localhost:8000/v1"   # use the address your server prints
#   export OPENAI_API_KEY="EMPTY"
import sys

from openai import OpenAI, APIConnectionError

# Recommended sampling from the Qwen4-35B-A3B model card
THINKING = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}
NON_THINKING = {"temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5}

VALID_EFFORTS = {"xhigh", "high", "low", "off"}


def ask(client: OpenAI, model: str, prompt: str, effort: str = "high") -> str:
    if effort not in VALID_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {sorted(VALID_EFFORTS)}")

    sampling = NON_THINKING if effort == "off" else THINKING
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        extra_body={"chat_template_kwargs": {"reasoning_effort": effort}},
        **sampling,
    )

    answer = []
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if reasoning:
            print(reasoning, end="", file=sys.stderr, flush=True)
        if delta.content:
            answer.append(delta.content)
    return "".join(answer)


def main() -> None:
    client = OpenAI()  # reads OPENAI_BASE_URL and OPENAI_API_KEY
    try:
        models = client.models.list().data
    except APIConnectionError:
        sys.exit("No server at OPENAI_BASE_URL. Start llama serve or vLLM first.")
    if not models:
        sys.exit("The server is running but reports no models.")

    model = models[0].id
    print(f"Using model: {model}", file=sys.stderr)

    fast = ask(client, model, "Name three uses of a SQL index.", effort="off")
    print("\n[effort=off]\n" + fast)

    careful = ask(client, model, "Is 2,147,483,647 prime? Explain briefly.", effort="high")
    print("\n[effort=high]\n" + careful)


if __name__ == "__main__":
    main()
```

What to expect:

- **Happy path:** reasoning text streams to stderr while the model thinks; the final answers print to stdout.
- **Failure path:** if no server is running, the script exits with a clear message instead of a stack trace. An invalid effort value raises `ValueError` before any request is sent.

**Framework caveat.** The model card warns that "the support for sampling parameters varies according to inference frameworks". It also recommends `top_k=20`, `min_p=0.0` and `repetition_penalty=1.0`, which are not standard OpenAI parameters. If your server documents them as extra request fields, add them to `extra_body`. Likewise, check that your server honours `chat_template_kwargs`; if it ignores the field, the model runs at its default effort, `"high"`.

New to calling models through an API like this? Our [Ollama tutorial](/blog/ollama-tutorial/) covers the same local-server pattern with a simpler setup.

---

## Choosing a Reasoning Effort

The model card defines four levels and adds two caveats worth knowing before you tune for speed:

- The model may decide a task is simple and answer without thinking, even when effort is not `"off"`.
- In multi-turn agent tasks, lower effort "does not always reduce overall task completion time". A model that thinks less can make more wrong tool calls and need more turns.

A practical default:

| Workload | Start with |
|---|---|
| Chat, extraction, classification | `"off"` with non-thinking sampling |
| Code generation, math, planning | `"high"` (the default) |
| Hard one-off problems where latency does not matter | `"xhigh"` |
| Agent loops | `"high"`, then measure total task time before lowering it |

The model card also says reasoning can run up to 262,144 tokens and the final response up to 131,072 tokens. Set `max_tokens` (or your server's equivalent) to a limit that fits your use case, or a single hard prompt can run for a long time.

---

## Common Mistakes

**1. Sizing hardware from the active parameter count.** "A3B" describes compute per token. Memory follows the total, which both official pages put well above 35B. Plan from the file size of the quantization you download.

**2. Using one set of sampling settings for every mode.** The model card gives different temperature, top_p and presence_penalty for thinking and non-thinking mode. Using thinking settings with effort `"off"` (or the reverse) can lower quality.

**3. Setting presence_penalty too high to fight repetition.** The model card says values between 0 and 2 can reduce endless repetition, but "a higher value may occasionally result in language mixing and a slight decrease in model performance".

**4. Treating the 1M context as free.** The window is a model limit. On local hardware, KV cache memory grows with context, so a long prompt can push you out of memory even when the weights fit. Retrieval is often cheaper; see [API vs local LLM](/blog/api-vs-local-llm/) for the trade-offs.

**5. Assuming every tool already supports it.** The blog says MLX support for the language model "is on its way to the official repository". New architectures often land in some runtimes before others. Check your runtime release notes before filing a bug against the model.

**6. Trusting community benchmark numbers as official.** The Hub page shows community evaluation results alongside the model. These are not Qwen's own numbers, and harnesses differ.

---

## FAQ

### What is Qwen4-35B-A3B?

It is an open-weight mixture-of-experts model from the Qwen team, released on December 4, 2026 under Apache-2.0, according to the Hugging Face blog and model card. It accepts text, image and video input, produces text, and has a native context window of 1,048,576 tokens.

### How much memory do I need to run Qwen 4 locally?

The official pages do not state a requirement. The GGUF repository lists the Q4_K_M build at about 33 GB of files, so you need more than that in RAM, VRAM or unified memory once you add the KV cache and your operating system. Measure with a short context first.

### What does "A3B" mean?

It means about 3 billion parameters are active for each token. The blog gives about 3.8B active, while the model card says 3B. Active parameters set the compute per token, not the memory needed to load the model.

### How do I turn off thinking in Qwen 4?

Set `reasoning_effort` to `"off"` through `chat_template_kwargs`. The model card says `enable_thinking=False` is equivalent to `"off"`. Switch to the non-thinking sampling settings at the same time.

### Can I run Qwen 4 with Ollama?

The sources used for this guide (the Hugging Face blog, the model card and the GGUF repository) do not mention an Ollama build. They cover llama.cpp, MLX, vLLM, SGLang and several cloud options. Check the Ollama library for availability before planning around it.

### Does Qwen 4 support images and video locally?

The model card lists image and video input. The GGUF repository includes a separate vision projector file (mmproj, about 614 MB) next to the language model files. Video in Transformers needs `torchcodec` and `ffmpeg`, according to the blog.

### What is MTP speculative decoding?

Multi-token prediction adds a small extra layer that predicts several upcoming tokens. The main model checks those guesses in one forward pass and keeps the ones it agrees with, so you get more tokens per step without changing the output distribution in principle. The blog measured a 22% speed-up on an Apple M5 with 3 draft tokens.

---

## Key Takeaways

- Qwen4-35B-A3B is an Apache-2.0 MoE model with text, image and video input and a 1M-token native context.
- Memory follows total parameters; speed follows active parameters. The Q4_K_M GGUF is about 33 GB.
- llama.cpp runs it with `llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:<quant>`, and MTP speculative decoding gave a 22% speed-up in the blog test.
- Control thinking with `reasoning_effort` (`xhigh`, `high`, `low`, `off`) and match sampling settings to the mode.
- Lower effort is not always faster for agents; measure end-to-end task time.

---

## What to Learn Next

- [GGUF models explained](/blog/gguf-models/): what the files in the Qwen 4 GGUF repository contain and how to pick one.
- [LLM quantization](/blog/llm-quantization/): why Q4_K_M and Q8_0 differ in size and quality.
- [Run LLMs locally](/blog/run-llms-locally/): compare local runtimes and serving engines.
- [Open-source LLM comparison](/blog/open-source-llm-comparison/): where Qwen fits among other open models.
- [Ollama tutorial](/blog/ollama-tutorial/): the simplest way to get a local model API running.
