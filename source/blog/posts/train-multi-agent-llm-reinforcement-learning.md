---
title: "Train Multi-Agent LLMs with Reinforcement Learning (2026)"
description: "Learn how LLM agents learn to cooperate through a shared team reward and GRPO, then run the TRL multi-agent swarm example on two GPUs."
date: "2026-12-03"
updatedAt: "2026-12-03"
slug: "train-multi-agent-llm-reinforcement-learning"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "advanced"
time: "14 min"
stack: ["Python", "TRL", "vLLM", "Qwen3", "Hugging Face Jobs"]
keywords: ["train multi-agent llm with reinforcement learning", "multi-agent reinforcement learning llm", "cooperative multi-agent rl", "llm agent swarm training", "trl grpo multi-agent", "team reward reinforcement learning", "how to train ai agents to communicate"]
sources: ["https://huggingface.co/blog/training-swarms", "https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation", "https://huggingface.co/papers/2611.08615"]
---

# Train Multi-Agent LLMs with Reinforcement Learning

You wire up four agents, give each one a tool to message the others, and run the task. The result is worse than a single agent. One agent answers before reading its inbox, another floods everyone with messages, and the token bill is four times higher. Adding more agents added more cost, not more coordination.

The reason is simple: the base model was never trained to work in a team. It has no idea when to talk, when to listen, or when to stop. Prompting can only go so far. A different approach is to train the team itself, so that cooperation becomes something the model has learned rather than something you hope for.

This guide explains how that works, using a reproducible example Hugging Face published on November 26, 2026, and shows how to run it yourself.

---

## What Changed

In [Swarms, Flocks, Gangs: How to build, train, and evaluate multi-agent systems](https://huggingface.co/blog/training-swarms), Hugging Face walks through training a four-agent team with reinforcement learning (RL) and releases the recipe as an example in the TRL library: [`examples/async_grpo_s3_aggregation`](https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation).

The experiment replicates the information-aggregation task from the s³ paper, [s3: Simple Scaling of Swarms via Cooperative Multi-agent RL](https://huggingface.co/papers/2611.08615) (Faria, Li, Geng, et al.). Here is what the blog post reports:

- **One model, four agents.** In the post's words: "We defined a four-agent system using one shared Qwen3-0.6B policy, with separate contexts and private inputs."
- **A task that requires talking.** Each agent receives one private integer from 1 to 99. The team succeeds if at least one agent submits all four numbers, correctly sorted.
- **Message tools.** Agents communicate through `message(to, text)`, `read_messages()` and `check_notifications()`.
- **Results after 75 updates.** Training success rose from 6.6% to 82.3% (first five updates compared with the last five). At checkpoint 75 the team solved 26 of 32 held-out problems. Generated tokens per team fell from about 13k to about 8k, while broadcasts per team rose from 2.38 to 5.73.
- **Training versus retrying.** The post estimates that an untrained team given eight attempts (best-of-8) succeeds 37.5% of the time at about 103,000 tokens per problem, while the trained team succeeds 82.3% of the time with one attempt at about 8,000 tokens.

The TRL example README reports a separate, shorter run: checkpoint 50 reached 60.9% success on held-out problems (standard error 3.5), compared with 4.7% for the base model. The s³ paper reports 93.2% four-agent success after 200 updates.

---

## Why Multi-Agent Systems Need Training

Most multi-agent systems today are orchestration: a planner, a researcher and a writer, each a prompted call to the same model, wired together with fixed roles. Our [multi-agent systems guide](/blog/multi-agent-systems/) covers that pattern. It works when you can design the coordination by hand.

The swarm approach is different. The s³ paper describes N copies of one model with no leader and no assigned roles. Each agent decides for itself how long to work alone and when to send or read messages. Nobody writes the coordination protocol. The team discovers it under training pressure.

Three ideas make this work.

### 1. A shared policy with separate contexts

There is one set of weights. Each agent runs that same model with its own conversation history and its own private input. As the Hugging Face post puts it, "We are not training four different models."

This matters for cost and for learning. You train and serve one model, and every agent's experience updates the same weights, so a communication habit learned by one agent is available to all of them.

### 2. A single team reward

Every agent receives the same reward, based on whether the team succeeded. The post uses:

```
reward = success × (1 − 0.25 × min(1, generated team tokens / 36,864))
```

The 36,864 comes from the team's allowance: 4 agents × (8,192 work tokens + 1,024 final-answer tokens). Success is worth 1.0, and a team that uses its full allowance loses up to a quarter of that. Failure is worth 0 no matter how cheap it was.

Why a team reward rather than rewarding each agent for its own answer? Because the individual version teaches selfishness. An agent rewarded only for its own correct answer has no reason to share its number. The s³ paper's information-aggregation results show the gap: 93% success with the team reward, 35% with online SFT and 13% with an individual reward.

### 3. Group-relative advantages (GRPO)

For each training problem, the setup runs eight independent team attempts and normalizes their rewards within that group. An attempt above the group average gets a positive advantage, one below gets a negative advantage. If you know [RLHF and its successors](/blog/rlhf-guide/), this is the GRPO idea: compare attempts at the same problem against each other instead of training a separate value model.

The post points out a consequence: every agent on a team receives that team's advantage, "including an agent whose own final answer was wrong." That is the credit assignment problem. The post states it directly: "A winning team can include weak actions, and we may end up rewarding them." Across many groups, the weak actions average out and the useful ones accumulate.

---

## The Reward Logic in Code

The code below is a small, dependency-free illustration of the reward and advantage logic described above. It is not the TRL implementation. The normalization uses the common GRPO form (subtract the group mean, divide by the standard deviation); check `async_grpo_s3_aggregation.py` in the TRL example for the exact version used there.

```python
# Python 3.10+, standard library only.
# Illustrates the team reward from the Hugging Face "training swarms" post.
from statistics import mean, pstdev

TOKEN_BUDGET = 4 * (8_192 + 1_024)  # 36,864 tokens per team


def team_success(private_numbers: list[int], final_answers: list[list[int] | None]) -> bool:
    target = sorted(private_numbers)  # duplicates are kept
    return any(answer == target for answer in final_answers)


def team_reward(private_numbers, final_answers, generated_tokens: int) -> float:
    if generated_tokens < 0:
        raise ValueError("generated_tokens must be non-negative")
    success = 1.0 if team_success(private_numbers, final_answers) else 0.0
    return success * (1 - 0.25 * min(1, generated_tokens / TOKEN_BUDGET))


def group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    if len(rewards) < 2:
        raise ValueError("need at least two attempts per problem to compare")
    mu = mean(rewards)
    sigma = pstdev(rewards)
    return [(r - mu) / (sigma + eps) for r in rewards]


numbers = [78, 5, 26, 5]

attempts = [
    # (final answer from each of the 4 agents, total generated tokens)
    ([None, [5, 5, 26, 78], None, None], 9_000),      # one agent got it, cheaply
    ([[5, 5, 26, 78]] * 4, 40_000),                    # everyone got it, over budget
    ([[5, 26, 78], None, None, None], 6_000),          # dropped a duplicate
    ([None, None, None, None], 2_000),                 # nobody answered
]

rewards = [team_reward(numbers, answers, tokens) for answers, tokens in attempts]
print([round(r, 3) for r in rewards])        # [0.939, 0.75, 0.0, 0.0]
print([round(a, 2) for a in group_advantages(rewards)])  # [1.21, 0.77, -0.99, -0.99]

# Failure path 1: every attempt fails, so every advantage is zero.
print(group_advantages([0.0, 0.0, 0.0, 0.0]))  # [0.0, 0.0, 0.0, 0.0]

# Failure path 2: a single attempt has nothing to be compared with.
try:
    group_advantages([1.0])
except ValueError as err:
    print(f"rejected: {err}")
```

Two things to notice in the output:

- **Cheap success beats expensive success.** Both successful teams get a positive advantage, but the one that used 9,000 tokens is pushed up harder than the one that blew the budget. This is how the token count fell during training without anyone telling the agents to be brief.
- **All-fail groups teach nothing.** When all eight attempts at a problem fail, every reward is 0 and every advantage is 0, so that problem produces no learning signal. This follows from the math rather than from the post, but it explains why the base model must succeed at least occasionally (the post's training run started at 6.6%) for group-relative RL to get started.

---

## Run the TRL Swarm Example

The TRL example README describes a two-GPU setup: vLLM serves the model on GPU 0 and the trainer runs on GPU 1. The commands below are copied from the [README](https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation) and run from the root of a TRL checkout.

### 1. Install

```bash
# From the root of a clone of https://github.com/huggingface/trl
pip install -e ".[vllm,kernels]" datasets httpx
```

The Hugging Face post's own job script installs the same extras and pins `vllm==0.32.0` (it also adds `trackio` for metrics). Pin the vLLM version to match the post if you want to reproduce its numbers.

### 2. Serve the model and train

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-0.6B --port 8000 \
    --max-model-len 40960 --max-num-seqs 512 --enable-prefix-caching \
    --logprobs-mode processed_logprobs --weight-transfer-config '{"backend":"nccl"}'

CUDA_VISIBLE_DEVICES=1 accelerate launch --num_processes 1 --mixed_precision bf16 \
    examples/async_grpo_s3_aggregation/async_grpo_s3_aggregation.py \
    --vllm-url http://127.0.0.1:8000 --teams-per-update 128 --updates 50 --concurrent-teams 128
```

Run the two commands in separate terminals. The README run uses 50 updates with 128 teams per update. The paper used 200 updates, and the README notes that `--updates 200` continues the same recipe.

Keep the vLLM flags exactly as written. The `--weight-transfer-config` setting configures how updated weights reach the inference server (NCCL here), and the long `--max-model-len` leaves room for each agent's growing multi-turn context. Check the vLLM documentation for your installed version before changing either one.

### 3. Evaluate a checkpoint

```bash
vllm serve Qwen3-0.6B-S3-Aggregation/checkpoint-50 --port 8000 \
    --max-model-len 40960 --max-num-seqs 512 --enable-prefix-caching

python examples/async_grpo_s3_aggregation/evaluate.py --url http://127.0.0.1:8000 \
    --model Qwen3-0.6B-S3-Aggregation/checkpoint-50 --name ckpt50 --episodes 192
```

This evaluates on 192 held-out problems. Run the same script against `Qwen/Qwen3-0.6B` first to get your own baseline. Without a baseline, a success rate on its own tells you little.

### No local GPUs?

The Hugging Face post runs the same recipe on Hugging Face Jobs with the `h200x2` hardware flavor, writing results to a storage bucket. It reports roughly five hours and about $50 for the 50-update run, and a TRL run on two H100s that took about 4.8 hours. The post's full `train-swarm.sh` script and job command are in the "Practical example" section of the [blog post](https://huggingface.co/blog/training-swarms); copy them from there rather than retyping, since they include the exact pins.

---

## Comparison: Ways to Get More From a Small Model

| Approach | What it costs | Reported result on this task | Source |
|---|---|---|---|
| Base Qwen3-0.6B team, one attempt | Inference only | 4.7% held-out success | TRL README |
| Untrained team, best-of-8 | About 103,000 tokens per problem | 37.5% (estimate) | Hugging Face post |
| Trained team, 50 updates | About 5 hours on 2 GPUs | 60.9% held-out success | TRL README |
| Trained team, 75 updates | 1 H200 trainer + 7 H200 rollout GPUs | 26 of 32 held-out problems | Hugging Face post |
| Trained team, 200 updates | Paper setup | 93.2% | s³ paper, as cited by the post |

The comparison that matters for production is the second row against the trained rows. Retrying a team that cannot coordinate is expensive and capped: on this task, a team that does not share information cannot succeed however many times you retry it. Training changes what each attempt can do.

---

## Common Mistakes

**Rewarding agents individually.** It feels fair, but it removes the incentive to help teammates. Use one team reward unless you have a specific reason not to. The s³ results above (13% versus 93%) show how large the gap can be.

**Starting from a model that never succeeds.** Group-relative methods need variation within each group. If the base team scores 0% on your task, every advantage is zero. Make the task easier, use a curriculum, or start from a stronger base before you spend GPU hours.

**Ignoring the token term.** Without a cost penalty, the cheapest path to reward is often to talk more. The post's reward subtracts up to 25% for token use. Note that the trained team sent more broadcasts but used fewer tokens in total; the post states that fewer tokens did not mean fewer messages.

**Comparing a trained team to a single untrained attempt.** That flatters training. The fair comparison is against best-of-N at a matched token budget, which is the comparison both the post and the paper make.

**Choosing a task that does not need communication.** If one agent can solve the problem alone, training a swarm only teaches agents to ignore each other. The number-sorting task is useful precisely because no agent can succeed without the others' numbers.

**Trusting success rate alone.** Inspect transcripts. The post warns that a winning team can include weak actions that get rewarded anyway. The evaluator's `--save-tokens` flag keeps each agent's full token context so you can read what happened. See our [agent evaluation guide](/blog/agent-evaluation/) for a broader approach.

---

## Best Practices

- **Design the reward before the agents.** Decide what team success means and how to penalize cost. Everything the agents learn follows from that definition.
- **Hold out problems.** Both the README and the post evaluate on problems the team never trained on.
- **Track behavior metrics, not just reward.** Tokens per team and messages per team told the post's authors how the team changed, not only whether it improved.
- **Start small.** A 0.6B model and a toy task let you debug the loop in hours, not weeks, before you scale up.

---

## FAQ

### What is multi-agent reinforcement learning for LLMs?

It is training a group of language-model agents with a reward that depends on how the group performs. In the setup described here, all agents share one model and one team reward, and RL updates that model so the team gets better at coordinating.

### Do I need a separate model for each agent?

No. The Hugging Face example uses one shared Qwen3-0.6B policy. Each agent has its own context and private input, but the weights are the same, so you train and serve a single model.

### Why use a team reward instead of rewarding each agent?

A team reward gives every agent a reason to help the others. In the s³ paper's information-aggregation experiment, the team reward reached 93% success while an individual reward reached 13%.

### How much hardware do I need to try this?

The TRL README uses two GPUs: one for vLLM inference and one for training. The Hugging Face post reports about five hours and about $50 for a 50-update run on Hugging Face Jobs with the `h200x2` flavor.

### Is this the same as RLHF?

It uses the same family of policy-gradient methods, but the reward is different. RLHF scores outputs with a reward model trained on human preferences. Here the reward is computed directly from whether the team solved the task and how many tokens it used.

### Can I use this approach for my own agents?

The pattern carries over: one shared policy, a team reward you can compute automatically, and grouped attempts per problem. You need a task with a checkable outcome and a base model that already succeeds sometimes. The TRL example is a template, not a general framework, so expect to write your own task and tool code.

### Does training make the team more expensive to run?

In the reported run it made the team cheaper. The Hugging Face post reports generated tokens per team falling about 37%, from about 13k to about 8k, because the reward penalized token use.

---

## Key Takeaways

- Multi-agent coordination can be trained rather than only prompted: one shared model, a team reward and RL.
- A team reward is what makes agents share information. Individual rewards teach agents to ignore each other.
- Group-relative advantages (GRPO) compare eight attempts at the same problem, so no value model is needed, but a group where every attempt fails gives no signal.
- A token penalty in the reward lowers cost without hand-written rules about brevity.
- The TRL `async_grpo_s3_aggregation` example reproduces the setup on two GPUs, with a reported 60.9% held-out success after 50 updates against 4.7% for the base model.

---

## What to Learn Next

- [Multi-Agent Systems: Solve Problems One Agent Cannot](/blog/multi-agent-systems/): the orchestration approach with roles and message passing.
- [RLHF Guide](/blog/rlhf-guide/): the reinforcement learning foundations behind GRPO-style training.
- [LLM Fine-Tuning Guide](/blog/llm-fine-tuning-guide/): when to fine-tune and how to prepare for it.
- [Hugging Face Training](/blog/huggingface-training/): the training stack that TRL builds on.
- [Agent Evaluation](/blog/agent-evaluation/): how to measure whether your agents actually improved.
