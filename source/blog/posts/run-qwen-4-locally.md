---
title: "Run Qwen 4 Locally: llama.cpp, MLX and vLLM Guide (2026)"
description: "Run Qwen4-35B-A3B on your own machine with llama.cpp or MLX. Covers MoE memory math, reasoning effort, MTP speedups and an OpenAI-compatible client."
date: "2026-12-05"
updatedAt: "2026-12-05"
slug: "run-qwen-4-locally"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "14 min"
stack: ["Qwen 4", "llama.cpp", "MLX", "vLLM", "Python", "OpenAI SDK"]
keywords: ["run qwen 4 locally", "qwen4-35b-a3b", "qwen 4 llama.cpp", "qwen 4 mlx", "qwen 4 gguf", "qwen 4 reasoning effort", "qwen 4 memory requirements", "qwen 4 vllm"]
sources: ["https://huggingface.co/blog/qwen4", "https://huggingface.co/Qwen/Qwen4-35B-A3B", "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main", "https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text"]
---

# Run Qwen 4 Locally: llama.cpp, MLX and vLLM Guide

Qwen4-35B-A3B is described as a model with "3B activated" parameters, which sounds like it should run on a laptop. It will not, at least not a typical one. The 4-bit files alone weigh over 30 GB. The gap between "active parameters" and "parameters you must hold in memory" is the single most important thing to understand before you download anything, and it applies to every Mixture-of-Experts (MoE) model you will meet.

This guide explains that gap from first principles, then shows how to run Qwen 4 with llama.cpp and MLX, how to control its reasoning effort, and how to call it from Python through an OpenAI-compatible API.

## What Changed

On December 4, 2026, Hugging Face published [Welcome Qwen 4](https://huggingface.co/blog/qwen4), covering the open release of **Qwen4-35B-A3B**. The key facts, with where each one comes from:

- **License:** Apache-2.0 (blog and [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- **Inputs and outputs:** text, image and video in, text out (blog).
- **Context window:** 1,048,576 tokens natively (model card).
- **Architecture:** an MoE decoder with a vision encoder. The model card lists 256 routed experts, with 8 routed experts plus 1 shared expert active per token.
- **Checkpoints:** BF16, FP8, GGUF and MLX versions are available on the Hub (blog).

The two primary sources describe the parameter count differently, so here are both:

| Source | Main parameters | Active per token | Extra parameters |
|---|---|---|---|
| Hugging Face blog | ~35B | ~3.8B | ~20.5B Per-Layer N-gram Embedding (PLE), ~56B total |
| Qwen model card | 35B | 3B | 20B n-gram embedding plus 2B MTP |

Either way, the number that matters for your hardware is the total, which is in the mid-50 billions.

## First Principles: Why "3B Active" Still Needs 30+ GB

### Compute follows active parameters, memory follows total parameters

In a dense model, every weight is used for every token. In an MoE model, each layer has many small feed-forward networks (experts) and a router that picks a few of them for each token. For Qwen4-35B-A3B, the router picks 8 of 256 experts, plus one shared expert that every token uses.

That gives you two different costs:

- **Compute per token** is roughly proportional to the active parameters. This is why an MoE model generates text at speeds closer to a small dense model.
- **Memory** is proportional to all parameters, because the router can pick any expert for the next token. Every expert has to be loaded and ready.

So you size your machine by the total parameter count and the quantization level, and you estimate speed by the active count.

### Quantization sets the actual file size

Quantization stores each weight in fewer bits. Real file sizes from the Hub (not estimates):

| Format | Repository | Size shown on the Hub |
|---|---|---|
| GGUF Q2_K | ggml-org/Qwen4-35B-A3B-GGUF | about 27.9 GB (three split files) |
| GGUF Q4_K_M | ggml-org/Qwen4-35B-A3B-GGUF | about 32.9 GB (three split files) |
| GGUF Q8_0 | ggml-org/Qwen4-35B-A3B-GGUF | about 49 GB (three split files) |
| MLX 4-bit, text only | mlx-community/Qwen4-35B-A3B-4bit-text | 31.3 GB |

The MLX card reports peak memory of "about 32 GB in a short generation test on an M3 Ultra." Long prompts need more, because the KV cache (the stored attention keys and values for every token in context) grows with context length. A 1M-token window is a capability of the model, not something a 64 GB machine can hold in practice.

The practical rule: you need the file size plus room for the KV cache plus room for your operating system. A machine with 32 GB of total memory cannot fit the Q4_K_M weights and still work. For background on the formats, see [GGUF models explained](/blog/gguf-models/) and [LLM quantization](/blog/llm-quantization/).

### Two extra pieces: PLE and MTP

- **Per-Layer N-gram Embeddings (PLE)** are large lookup tables. A lookup only reads the rows for the current tokens, so these parameters are much cheaper to keep on slower storage than expert weights. The blog says oMLX supports "PLE offloading to SSD", which reduces how much fast memory you need.
- **Multi-Token Prediction (MTP)** is a small head that guesses several upcoming tokens at once. The main model checks the guesses in a single forward pass and keeps the ones it agrees with. This is speculative decoding with a built-in drafter: the output is the same as normal decoding, it just arrives faster when the guesses are right.

## Tutorial: Run Qwen 4 with llama.cpp

llama.cpp runs GGUF files on CPU, Apple Silicon and consumer GPUs. The blog uses the `llama` command with `-hf`, which downloads the model from the Hub.

**Note on quant tags:** the blog's examples use a `Q6_K` tag, but when this guide was written the [GGUF repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) listed Q2_K, Q4_K, Q4_K_M and Q8_0 files and no Q6_K. This guide uses `Q4_K_M`, which the blog also uses in its MTP example. Check the repository before you pick a tag.

Chat in the terminal:

```sh
llama cli -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
```

Start a server that exposes an OpenAI-compatible API:

```sh
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
```

### Turn on MTP for faster generation

The blog's MTP command enables the built-in drafter with up to 3 draft tokens:

```sh
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --spec-type draft-mtp --spec-draft-n-max 3
```

The blog reports that this increased generation speed by 22% on an Apple Silicon M5 with the Q4 quant. Your gain depends on how often the drafts are accepted, which varies with the task. The repository also contains separate `mtp-*.gguf` drafter files and an `mmproj` vision projector file. The blog does not say how `-hf` selects them, so watch the server log to confirm what was loaded.

## Tutorial: Run Qwen 4 with MLX on a Mac

The [mlx-community card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) gives this install line, which installs mlx-lm from an open pull request rather than a release:

```sh
pip install -U git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2140/head
```

Then generate, using the command from the blog:

```sh
mlx_lm.generate --model mlx-community/Qwen4-35B-A3B-4bit-text \
  --prompt "Explain sparse attention like I am 5" \
  --max-tokens 4096
```

To lower the reasoning effort, the blog says to add `--chat-template-config '{"reasoning_effort": "low"}'`.

This conversion is text only. Its card says "The vision encoder and the MTP head are not included." The blog names oMLX as the MLX option that supports image input, MTP and PLE offloading to SSD.

## Controlling Reasoning Effort

Qwen 4 thinks before it answers by default. The model card lists four levels for `reasoning_effort`: `xhigh`, `high` (the default), `low` and `off`. Setting `enable_thinking=False` is equivalent to `off`. The card also notes that the model may decide a task is simple and answer without thinking, even at a level other than `off`.

The model card recommends different sampling settings for each mode:

| Setting | Thinking mode | Non-thinking mode |
|---|---|---|
| temperature | 1.0 | 0.7 |
| top_p | 0.95 | 0.80 |
| top_k | 20 | 20 |
| min_p | 0.0 | 0.0 |
| presence_penalty | 0.0 | 1.5 |
| repetition_penalty | 1.0 | 1.0 |

The card says `presence_penalty` can be set between 0 and 2 to reduce endless repetition, but higher values may cause language mixing and a slight drop in quality. It also allows up to 262,144 tokens of reasoning and 131,072 tokens of final response.

## Call Qwen 4 from Python

Every server in this guide speaks the OpenAI chat completions format, so one client works for all of them. The model card's Python example passes `chat_template_kwargs` inside `extra_body`, and that is what the code below does. The blog documents `chat_template_kwargs` for the vLLM and SGLang servers. For `llama serve`, the blog does not show it, so check the server log or the llama.cpp server docs to confirm that your build supports it.

```python
# pip install -U openai   (install line from the Qwen4-35B-A3B model card)
# Pin the version you test with in requirements.txt, for example openai==<your tested version>.
import os
import sys

from openai import APIConnectionError, APIStatusError, OpenAI

REASONING_LEVELS = {"xhigh", "high", "low", "off"}

# Sampling settings from the model card. top_k and min_p are left at server defaults
# because they are not standard OpenAI parameters.
THINKING = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}
NON_THINKING = {"temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5}

BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1")
client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("QWEN_API_KEY", "EMPTY"))


def served_model_id() -> str:
    models = client.models.list().data
    if not models:
        raise RuntimeError(f"No models are loaded on the server at {BASE_URL}")
    return models[0].id


def ask(prompt: str, reasoning_effort: str = "low", max_tokens: int = 4096) -> str:
    if reasoning_effort not in REASONING_LEVELS:
        raise ValueError(f"reasoning_effort must be one of {sorted(REASONING_LEVELS)}")

    sampling = NON_THINKING if reasoning_effort == "off" else THINKING
    completion = client.chat.completions.create(
        model=served_model_id(),
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"reasoning_effort": reasoning_effort}},
        **sampling,
    )

    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError("Output hit max_tokens. Raise max_tokens or lower reasoning_effort.")
    return choice.message.content or ""


if __name__ == "__main__":
    try:
        print(ask("In two sentences, what is a Mixture-of-Experts model?", reasoning_effort="off"))
        print(ask("Is 1,048,573 a prime number? Explain briefly.", reasoning_effort="high"))
    except APIConnectionError:
        sys.exit(f"Could not reach {BASE_URL}. Is the server running, and is the port correct?")
    except APIStatusError as err:
        sys.exit(f"Server returned HTTP {err.status_code}: {err.message}")
```

How it handles the failure paths:

- **Server not running or wrong port:** `APIConnectionError` produces a clear message instead of a stack trace. Set `QWEN_BASE_URL` to the address your server prints at startup. The default of port 8000 matches the vLLM examples in the blog.
- **Unknown model name:** instead of guessing the model ID each server expects, the code asks the server which model it has loaded.
- **Truncated output:** in thinking mode the reasoning uses up output tokens before the answer starts. If generation stops at `max_tokens`, the code raises an error rather than returning a half answer.
- **Invalid effort level:** rejected before any request is sent.

Depending on the server and its reasoning parser, the thinking text may be returned separately from `message.content` or not at all. The code only relies on the final content.

## Serving on Data Center GPUs with vLLM

If you have server hardware, the model card's quickstart is:

```sh
pip install vllm
vllm serve "Qwen/Qwen4-35B-A3B"
```

The blog's vLLM and SGLang recipes serve the BF16 checkpoint on a single NVIDIA H200 with 141 GB of memory. On that setup the blog reports about 330 tokens per second for a single vLLM request and about 2,660 output tokens per second across 64 concurrent requests. Those are the blog's numbers for that hardware, not something to expect on a workstation. The Python client above works unchanged against this server. For the bigger picture on batching and throughput, see [LLM inference and serving](/blog/llm-inference-and-serving/).

## Common Mistakes

1. **Sizing hardware by active parameters.** "A3B" tells you the speed class, not the memory you need. Use the file sizes in the table above.
2. **Requesting a quant that does not exist.** The blog's `Q6_K` examples did not match the GGUF repository listing at the time of writing. A wrong tag fails at download time.
3. **Expecting images to work with the text-only MLX build.** `Qwen4-35B-A3B-4bit-text` has no vision encoder. Use oMLX or a full checkpoint for image input.
4. **Using one set of sampling settings for both modes.** A presence penalty of 1.5 is recommended for non-thinking mode only. The thinking settings use 0.0.
5. **Setting `max_tokens` too low with high reasoning effort.** The model can spend the whole budget thinking and never reach the answer.
6. **Assuming the 1M context is free.** The KV cache grows with every token in context. Long contexts need far more memory than the weights alone.

## Best Practices

- **Start with `reasoning_effort="off"` or `"low"`** for extraction, formatting and short answers, and raise it only for tasks that fail without reasoning.
- **Benchmark MTP on your own prompts.** The 22% figure is for one device and quant. Measure tokens per second with and without `--spec-type draft-mtp`.
- **Keep the client server-agnostic.** Point it at llama.cpp on a laptop during development and at vLLM in production by changing one environment variable.
- **Record the exact model file and quant** you evaluated, so a later download of a different quant does not silently change quality.

## FAQ

### What is Qwen4-35B-A3B?

It is an open-weight, Apache-2.0 Mixture-of-Experts model from the Qwen team that takes text, image and video input and produces text. It has 35B main parameters, with roughly 3B to 3.8B active per token depending on which source you read.

### How much memory do I need to run Qwen 4 locally?

The Q4_K_M GGUF files are about 32.9 GB and the 4-bit MLX build is 31.3 GB, so plan for more than that once you add the KV cache and your operating system. Q2_K is smaller at about 27.9 GB, with more quality loss.

### Is Qwen 4 available in Ollama?

The Hugging Face blog covers llama.cpp, MLX, Transformers, vLLM and SGLang, and does not mention Ollama. Check the Ollama model library directly before assuming it is there. Our [Ollama tutorial](/blog/ollama-tutorial/) covers how Ollama works if you prefer that workflow.

### How do I turn off thinking in Qwen 4?

Pass `reasoning_effort` set to `off` through `chat_template_kwargs`, or set `enable_thinking=False`, which the model card says is equivalent. With mlx-lm, use `--chat-template-config '{"reasoning_effort": "low"}'` with the level you want.

### What does "A3B" mean in the model name?

It means about 3 billion parameters are active for each token. The rest of the experts are loaded in memory but are not used for that token.

### Does MTP change the model's answers?

No. The drafter only proposes tokens, and the main model accepts or rejects them, so the output matches normal decoding. What changes is speed.

### Can I use Qwen 4 for RAG and agents?

Yes. The blog includes tool-calling examples and its vLLM recipe enables a Qwen 4 tool-call parser, and the long context helps with large retrieved documents. Start with [run LLMs locally](/blog/run-llms-locally/) for the surrounding setup, and keep prompts well under the context limit to control memory.

## Key Takeaways

- Qwen4-35B-A3B is an Apache-2.0 MoE model with text, image and video input and a 1,048,576-token native context.
- MoE models need memory for all parameters and compute for active parameters. "3B active" still means 30+ GB at 4-bit.
- Use llama.cpp with `Q4_K_M` on most hardware, or the MLX 4-bit build on Apple Silicon. Verify quant tags against the repository.
- Control thinking with `reasoning_effort` (`xhigh`, `high`, `low`, `off`) and switch sampling settings with the mode.
- MTP speculative decoding gives faster output with the same answers. The blog reports 22% on an M5.
- One OpenAI-compatible client works across llama.cpp, vLLM and SGLang.

## What to Learn Next

- [Run LLMs Locally](/blog/run-llms-locally/): the broader local setup, tools and trade-offs
- [GGUF Models Explained](/blog/gguf-models/): what the quant names mean and how to choose one
- [LLM Quantization](/blog/llm-quantization/): how lower-bit weights affect quality and memory
- [LLM Hardware Guide](/blog/llm-hardware-guide/): choose a machine for the models you want to run
- [Open Source LLM Comparison](/blog/open-source-llm-comparison/): see where Qwen fits among open models
