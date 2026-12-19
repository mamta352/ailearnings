---
title: "Few-Shot vs Zero-Shot Prompting: When Examples Help"
description: "Few-shot prompting explained with Python code: how many examples to use, how to choose them, and how to test whether they beat zero-shot."
date: "2026-03-13"
slug: "few-shot-prompting-explained"
keywords: ["few-shot prompting", "few-shot learning", "LLM examples", "in-context learning", "prompt examples"]
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "10 min"
stack: ["Python", "OpenAI API", "LangChain"]
updatedAt: "2026-12-08"
---

# Few-Shot Prompting Explained – Improve LLM Output

One of the most reliable ways to improve LLM output quality is to show the model examples of what you want. This is called few-shot prompting, and it consistently outperforms vague instructions alone. For developers building AI features, few-shot prompting is a go-to technique for getting predictable, well-formatted responses.

---

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-08. The Python in this post ran against a fake client that returns scripted replies, so the message building and the comparison code are verified. No real model was called, so no accuracy figure is claimed for any prompt here.

## What is Few-Shot Prompting

Few-shot prompting is the practice of providing a small number of input/output examples in the prompt before presenting your actual task. The model learns the pattern from the examples and applies it to new inputs.

The term comes from machine learning, where "few-shot learning" means training a model on very few examples. In the context of LLMs, it refers to examples provided directly in the prompt at inference time, without any model retraining. This is also called **in-context learning**.

- **Zero-shot**: No examples, just the instruction
- **One-shot**: One example provided
- **Few-shot**: Two to five examples provided
- **Many-shot**: Five or more examples (becoming common with larger context windows)

---

## Why Few-Shot Prompting Matters for Developers

When you specify output format in prose, "return a JSON object with company and role fields", the model might comply, or it might add extra explanation, use slightly different field names, or wrap the JSON in markdown code fences.

When you show an example of exactly what you want, the model calibrates to your format precisely. This matters most in production systems where code parses the model's output.

Few-shot prompting is also critical when:
- The task has domain-specific conventions the model might not guess
- The output requires a nuanced tone or style that is hard to describe
- You need consistent formatting across hundreds of different inputs
- Zero-shot prompting produces inconsistent or low-quality results

For more on where few-shot fits among other techniques, see [prompt engineering techniques](/blog/prompt-engineering-techniques/).

---

## How Few-Shot Prompting Works

The model uses the examples to infer:
1. The expected input format
2. The expected output format
3. The scope of the task (what to include/exclude)
4. The style and tone of the response

### Basic Template

```
[Task description]

Input: [example 1 input]
Output: [example 1 output]

Input: [example 2 input]
Output: [example 2 output]

Input: [your actual input]
Output:
```

### Key Principles

**Quality over quantity**: Two excellent examples outperform five mediocre ones. Pick examples that are clear, representative, and cover edge cases.

**Coverage**: Examples should represent the range of inputs you expect. If your task has different input types, include examples of each.

**Consistency**: All examples must follow the same format. Inconsistent formatting confuses the model about what the expected output actually is.

**End on the right pattern**: The last line before the model generates should follow the same pattern as the examples. Do not add extra instructions after the examples, they break the pattern.

---

## Practical Examples

### Structured Extraction

```
Extract the company name and job title from job posting text.

Input: "We are hiring a Senior ML Engineer at Stripe to build fraud detection models."
Output: {"company": "Stripe", "role": "Senior ML Engineer"}

Input: "Anthropic is looking for a Research Scientist focused on AI safety."
Output: {"company": "Anthropic", "role": "Research Scientist"}

Input: "Join the infrastructure team at Cloudflare as a Staff Engineer."
Output:
```

### Sentiment Classification with Nuance

```
Classify the sentiment as Positive, Negative, Mixed, or Neutral.

Input: "The product is well-designed but shipping took three weeks."
Output: Mixed

Input: "Absolutely love it. Best purchase I've made this year."
Output: Positive

Input: "It arrived on time but stopped working after two days."
Output: Negative

Input: "It's fine. Does what it says."
Output:
```

### Code Transformation

```
Convert Python 2 print statements to Python 3 syntax.

Input: print "Hello, world!"
Output: print("Hello, world!")

Input: print "Value:", x
Output: print("Value:", x)

Input: print "Error:", msg, "in line", line_num
Output:
```

### Python Implementation

```python
from openai import OpenAI

client = OpenAI()

def few_shot_extract(job_posting: str) -> str:
    examples = [
        ("We are hiring a Senior ML Engineer at Stripe.",
         '{"company": "Stripe", "role": "Senior ML Engineer"}'),
        ("Anthropic is looking for a Research Scientist.",
         '{"company": "Anthropic", "role": "Research Scientist"}'),
    ]

    messages = [
        {"role": "system", "content":
         "Extract company name and job title. Return only valid JSON."}
    ]

    for user_text, assistant_text in examples:
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})

    messages.append({"role": "user", "content": job_posting})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message.content
```

Using alternating user/assistant messages to encode examples is the modern pattern for chat-based APIs. It is more reliable than embedding examples in a single text block.

---

## Few-Shot or Zero-Shot: How to Decide

Start with zero-shot. It is the cheapest prompt, and it shows you what the model already does without help. Add examples when you see a specific failure.

**Zero-shot is usually enough when:**
- The task is clear and common, such as language detection, broad topic labels or standard summaries.
- The output is short and simple: one label, yes or no, a short phrase.
- You are prototyping and want fast iteration.

**Add examples when:**
- Code parses the output and the format drifts between calls.
- Categories overlap and you need to show which way an edge case goes.
- The task follows conventions the model cannot guess, such as your own JSON schema or tone.

| | Zero-shot | Few-shot |
|---|---|---|
| Input tokens per call | Fewest | Plus every example, on every call |
| Format consistency | Varies | Usually better, if examples agree |
| Edge cases | Model default | Controlled by your examples |
| Upkeep | Instruction only | Examples need curating and versioning |

The cost is direct: extra tokens per day equal the tokens in your examples, times requests per day, times your provider's price per input token. Work that out for your volume before adding five examples to a high-traffic route.

### Decide with a test set, not a hunch

Run both prompts on the same labeled inputs, and keep the test inputs out of your examples. If few-shot is not clearly better, the extra tokens are not earning their place. If it is worse, your examples are teaching the wrong pattern.

```python
SENTIMENT_SYSTEM = "Classify the sentiment as Positive, Negative, Mixed or Neutral. Return only the label."

SENTIMENT_EXAMPLES = [
    ("The product is well-designed but shipping took three weeks.", "Mixed"),
    ("Absolutely love it.", "Positive"),
    ("It arrived on time but stopped working after two days.", "Negative"),
]

TEST_SET = [
    {"input": "Great screen, but the battery dies by noon.", "expected": "Mixed"},
    {"input": "Works perfectly and arrived early.", "expected": "Positive"},
    {"input": "Broke on the first day.", "expected": "Negative"},
    {"input": "It is a phone.", "expected": "Neutral"},
]


def label(text: str, examples=()) -> str:
    messages = [{"role": "system", "content": SENTIMENT_SYSTEM}]
    for user_text, assistant_text in examples:
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
    messages.append({"role": "user", "content": text})
    response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, temperature=0)
    return response.choices[0].message.content.strip()


def accuracy(examples=()) -> tuple[float, list[tuple[str, str, str]]]:
    wrong = []
    for case in TEST_SET:
        got = label(case["input"], examples)
        if got != case["expected"]:
            wrong.append((case["input"], case["expected"], got))
    return 1 - len(wrong) / len(TEST_SET), wrong


zero_shot_score, _ = accuracy()
few_shot_score, few_shot_misses = accuracy(SENTIMENT_EXAMPLES)
print(f"zero-shot {zero_shot_score:.2f}, few-shot {few_shot_score:.2f}")
for text, expected, got in few_shot_misses:
    print(f"expected {expected}, got {got}: {text}")
```

Read the misses, not only the score. A miss on the "Neutral" case tells you to add a Neutral example, which is a better next step than adding more of the labels that already work.

---

## Tools and Frameworks

**LangChain FewShotPromptTemplate**: A template class that formats few-shot examples automatically. Supports dynamic example selection based on similarity to the input.

**LangChain ExampleSelector**: Selects the most relevant examples from a larger pool using semantic similarity. Useful when you have many examples and want to inject the most relevant ones dynamically.

**DSPy**: Optimizes few-shot example selection automatically from a dataset. Reduces the manual work of picking good examples.

**OpenAI fine-tuning**: When you have hundreds of examples, fine-tuning converts them into model weights. More expensive upfront but produces faster, cheaper inference than injecting examples every request.

---

## Common Mistakes

**Too few examples for complex tasks**: For simple classification, one or two examples may suffice. For complex extraction with many edge cases, you need five or more. Match example count to task complexity.

**Non-representative examples**: If all your examples show easy, clean inputs, the model will struggle on messy real-world data. Include examples with typos, abbreviations, and edge cases.

**Examples that contradict each other**: Inconsistent examples are worse than no examples. The model cannot infer a consistent rule from contradictory data.

**Putting instructions after the examples**: The model expects the task input to follow the example pattern. Adding post-example instructions breaks the format and reduces accuracy.

**Not testing on held-out examples**: Always validate few-shot performance on examples not used in the prompt. The model should generalize, not just repeat.

---

## Best Practices

- **Start with three examples**: This is usually the sweet spot for cost vs. quality. Add more only if performance is insufficient.
- **Use real data for examples**: Examples from your actual production data perform better than manually crafted ones.
- **Order examples thoughtfully**: Put the most typical example last, closest to where the model generates, and test the order you choose.
- **Test the prompt, not just the examples**: The task description and format still matter. Few-shot examples do not compensate for a badly worded instruction.
- **Include the unknown case**: Add at least one example that shows what to return when a field is missing or the input does not fit. This discourages guessing on incomplete inputs.
- **Version your example sets**: When you update examples, track what changed and why. Example quality drift is a common silent failure.

---

## Key Takeaways

- Few-shot prompting provides input/output examples directly in the prompt, no model retraining required, making it a pure inference-time technique
- A few well-chosen examples beat many mediocre ones; quality and representativeness matter more than quantity
- Example order can change the output, so put the most typical example last and test the order you choose
- Inconsistent examples are worse than no examples; every example in a set must follow the exact same format
- Using alternating user/assistant message turns to encode examples is more reliable than embedding them in a single text block
- Few-shot prompting is most valuable when zero-shot produces inconsistent formats, when domain-specific conventions apply, or when code parses the model output
- Always validate few-shot performance on held-out examples, the model should generalize, not memorize
- When you have hundreds of examples, fine-tuning converts them into model weights and is cheaper at scale than injecting examples on every request

---

## FAQ

**What is the difference between zero-shot and few-shot prompting?**
Zero-shot prompting gives only an instruction with no examples. Few-shot prompting includes two to five input/output examples before the actual task. Zero-shot is faster and cheaper; few-shot gives the model explicit format calibration.

**How many examples do I need for few-shot prompting to work?**
For most tasks, two to three examples is the starting point. For simple classification, one example may suffice. For complex extraction with many edge cases, five or more examples are often necessary. Match example count to task complexity.

**Can I use few-shot prompting with structured JSON outputs?**
Yes, and it is highly effective. Show the model an exact JSON example in the assistant turn, then use `response_format: {"type": "json_object"}` at the API level. The example calibrates field names and structure; the API parameter enforces valid JSON.

**Does the order of examples matter?**
It can. Examples nearer the real input often have more pull, so put the most typical one last and keep your only edge-case example out of the first slot. Check the order on your test set rather than assuming.

**When should I use fine-tuning instead of few-shot prompting?**
When you have hundreds of labeled examples and the same prompt runs at high volume. Fine-tuning moves the examples into model weights, which removes the per-request token cost of sending them. Where the break-even sits depends on your volume and your provider's pricing, so work it out for your case.

**Why do my few-shot examples work in the playground but fail in production?**
Playground test inputs are often clean and simple. Production inputs are messy, have unusual formatting, and hit edge cases your examples did not cover. Build your example set from actual production data samples, including messy and ambiguous inputs.

**Can few-shot prompting replace a clear task instruction?**
No. Examples calibrate format and edge cases, they do not replace a clear task description. A poorly worded instruction with good examples still underperforms a clear instruction with good examples. Use both together.

---

## What to Learn Next

- [Prompt Engineering Techniques](/blog/prompt-engineering-techniques/), 17 techniques, a test set and common mistakes
- [Chain-of-Thought Prompting Explained](/blog/chain-of-thought-prompting/), add step-by-step reasoning to improve accuracy on complex tasks
- [Prompt Templates for AI Applications](/blog/prompt-templates/), structure and manage reusable prompts at scale
