---
title: "Evaluating an Agent: Tool Choice and Final Answers"
description: "Module 4, section 3: write a labeled test set, measure whether the model picks the right tool with the right arguments, and re-run it after every change."
date: "2026-12-13"
slug: "agent-evals"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "25 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** score an agent on tool selection, argument accuracy and final answers, and re-run the same test set after every change to the prompt, the tool descriptions or the model.

**Prerequisites:** [section 1](/paths/ai-engineer/agent-basics/) and [section 2](/paths/ai-engineer/agent-tool-calling/). The code continues from them, so `client`, `TOOLS`, `run_agent` and `call_tool` already exist.

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted tool calls, so the loop, dispatch, validation and evaluation code is verified. No real model was called, so this lesson makes no claim about how often a real model picks the right tool. Run the checks in section 3 against your own model before relying on an agent.

---

## The problem

You change a tool description and the agent feels better on the three questions you tried. Did it improve? You cannot tell by eye, because the model gives different results on different questions and sometimes on the same one. An agent needs a test set the way code needs unit tests: fixed inputs, known expected behaviour, and a number you compare before and after a change.

Measure in layers. Tool selection and arguments need only one model call per question. Final answers need the whole loop. Check the cheap layers first.

## Layer 1: did it pick the right tool with the right arguments?

Write cases where you know what should happen, including cases where no tool should be used.

```python
CASES = [
    {"question": "What is the status of order A1001?", "tool": "get_order_status", "args": {"order_id": "A1001"}},
    {"question": "Where is order A1002?", "tool": "get_order_status", "args": {"order_id": "A1002"}},
    {"question": "What is 12 * 7?", "tool": "calculate", "args": {"expression": "12 * 7"}},
    {"question": "What can you do?", "tool": None, "args": None},
]


def first_call(question: str):
    reply = client.chat.completions.create(
        model=MODEL, messages=[SYSTEM, {"role": "user", "content": question}], tools=TOOLS
    ).choices[0].message
    if not reply.tool_calls:
        return None, None
    call = reply.tool_calls[0]
    return call.function.name, json.loads(call.function.arguments)


def evaluate_tool_choice(cases):
    selected = exact_args = 0
    for case in cases:
        name, args = first_call(case["question"])
        if name == case["tool"]:
            selected += 1
            if args == case["args"]:
                exact_args += 1
            else:
                print("ARGS differ:", case["question"], "| expected", case["args"], "| got", args)
        else:
            print("TOOL differs:", case["question"], "| expected", case["tool"], "| got", name)
    n = len(cases)
    return {"selection": selected / n, "arguments": exact_args / n}


print(evaluate_tool_choice(CASES))
```

`selection` is the share of questions where the tool name was right, including "no tool". `arguments` is the share where the name and every argument were right. The second number can never exceed the first. The printed lines tell you which case to look at.

Exact match on arguments is strict on purpose. For free text arguments you may need a looser check, such as comparing after trimming spaces or lowercasing, but start strict and relax only where the difference does not matter.

## Layer 2: is the final answer right?

Some questions need several steps, so check the end result. Pick answers you can verify from your own data, and check for the key fact, not the exact sentence.

```python
ANSWER_CASES = [
    {"question": "What is the status of order A1001?", "must_contain": "shipped"},
    {"question": "What is the total of order A1001 doubled?", "must_contain": "85"},
    {"question": "What is the status of order Z9999?", "must_contain": "not found"},
]


def evaluate_answers(cases):
    passed = 0
    for case in cases:
        result = run_agent(case["question"])
        answer = (result["answer"] or "").lower()
        if case["must_contain"] in answer:
            passed += 1
        else:
            print("FAIL:", case["question"], "->", result["answer"], "| steps:", result["steps"])
    return passed / len(cases)


print("answers:", evaluate_answers(ANSWER_CASES))
```

A substring check is crude, but it is cheap, repeatable and honest about what it tests. If you need to judge free-form answers, you can ask a second model to grade them, but check the grader against answers you graded by hand first.

## Keep a record

Write the scores and the settings that produced them to a file after every run, with the date, the model name and the prompt version. Compare the new run with the last one before you accept a change. A drop on a case that used to pass is a regression, even if the average went up.

```python
import datetime

record = {
    "date": datetime.date.today().isoformat(),
    "model": MODEL,
    "tool_choice": evaluate_tool_choice(CASES),
    "answers": evaluate_answers(ANSWER_CASES),
}
print(json.dumps(record, indent=2))
```

## Exercise

1. Add 10 questions that should call `get_order_status` and 5 that should call `calculate`. Vary the wording, for example "has my parcel shipped, id A1002".
2. Add 5 questions that need no tool, and 5 ambiguous ones, such as an order id with a typo.
3. Run `evaluate_tool_choice` and write down both numbers.
4. Change one tool description, run it again, and compare. Look at every case whose result changed.

**Check yourself:** you should be able to say which cases the change fixed and which it broke. If you cannot name them, the test set is too small.

## Common mistakes

- **Judging by a handful of examples.** One good run is not a measurement.
- **Changing several things at once.** You will not know which change helped.
- **Only testing questions that need a tool.** The "no tool needed" cases catch an agent that calls tools for everything.
- **Trusting an average.** Read the individual failures, because a single case can show a real bug.
- **Testing once.** A model can answer differently each time, so repeat the set a few times and look at the spread.

## FAQ

**How many test cases do I need?**
Enough that one case changing is visible but not alarming. Twenty to fifty well chosen cases are far more useful than three, and you can add a case every time you find a failure in real use.

**Do I need a different test set for each layer?**
No. Use one set of questions and record the expected tool, arguments and answer for each.

**What about agents whose tools change data?**
Test them against a copy or a fake. Never run an evaluation on production data.

**Why measure arguments separately from the tool name?**
Because the failures differ. A wrong tool points at the descriptions, and wrong arguments point at the schema, the argument descriptions or the question wording.

**Can I automate this?**
Yes. Run it as a script in your tests or CI and fail the build if a score drops below the last recorded value. A later module covers evaluation gates.

## Key takeaways

- Test an agent with a labeled set, not by eye.
- Measure tool selection and arguments first, then the final answer.
- Include cases where no tool should be used.
- Record scores with the date, model and prompt, and compare each change to the last run.
- Read the failures, not just the average.

## What to learn next

Previous: [Tools](/paths/ai-engineer/agent-tool-calling/). Next module: [Harness engineering](/paths/ai-engineer/#module-5) (lesson planned). For reference, see [Agent Evaluation](/blog/agent-evaluation/) and [Build AI Agents](/blog/build-ai-agents/).
