---
title: "Python Setup for AI Projects: Environment and API Keys"
description: "Module 1, section 2: create an isolated Python environment, keep your API key out of your code and git history, and check the setup before you build."
date: "2026-12-13"
slug: "python-setup"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "beginner"
time: "15 min"
stack: ["Python", "OpenAI SDK"]
---

**After this section you can** create a project environment, store an API key outside your code, and run a check that tells you what is missing.

**Prerequisites:** Python 3.10 or newer installed, and a terminal. Check with `python3 --version`.

**Tested with:** Python 3.13 and `openai` 3.66.0, run on 2026-12-13. The code ran against a fake client that returns scripted replies, so the structure, calls and parsing are verified. No real model was called, so the example replies are not real model output. Run it with your own key before relying on it.

---

## The problem

Two things go wrong in the first week of most AI projects. A package installed for one project breaks another, and an API key pasted into a file ends up in a public repository. Both are avoided by setting up the project once, properly.

## Step 1: an environment for the project

A virtual environment is a folder that holds the packages for one project. Create one and install the SDK inside it:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai
pip freeze > requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. The `requirements.txt` file records the exact versions you installed, so you or a teammate can rebuild the same environment with `pip install -r requirements.txt`. Add `.venv/` to your `.gitignore`, because the environment can be rebuilt and should not be committed.

## Step 2: keep the key out of your code

The key belongs in an environment variable, not in a source file. Set it in your shell for the session:

```bash
export OPENAI_API_KEY="paste-your-key-here"
```

Then read it in code. This function fails with a clear message instead of a confusing error from deep inside the SDK:

```python
import os


def require_key(name: str = "OPENAI_API_KEY") -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set. Export it in your shell before running this script.")
    return value


os.environ.pop("OPENAI_API_KEY", None)
try:
    require_key()
except RuntimeError as exc:
    print("missing key is reported:", exc)

os.environ["OPENAI_API_KEY"] = "test-value"
print("present key is accepted:", bool(require_key()))
```

The first call checks the failure path and the second checks the working path. Never print the key itself, even while debugging, because log output gets copied into chats and tickets.

If you prefer a file, put the key in a `.env` file and load it with a package such as `python-dotenv`. Whichever you choose, add `.env` to `.gitignore` before the first commit. Git keeps history, so a key committed once stays in the history even if you delete the file later. If that happens, revoke the key at the provider and create a new one.

```gitignore
.venv/
.env
__pycache__/
```

## Step 3: check the setup

Run a short script before building anything. It reports the Python version, whether the SDK imports and whether a key is present:

```python
import os
import sys

problems = []
if sys.version_info < (3, 10):
    problems.append(f"Python {sys.version_info.major}.{sys.version_info.minor} is older than 3.10")
try:
    import openai
    print("openai version:", openai.__version__)
except ImportError:
    problems.append("the openai package is not installed in this environment")
if not os.environ.get("OPENAI_API_KEY"):
    problems.append("OPENAI_API_KEY is not set")

print("python:", sys.version.split()[0])
print("problems:", problems if problems else "none")
```

Fix each line it reports, then run it again until it says `none`.

## Common mistakes

- **Installing into the system Python.** Activate the environment first. If `pip` lists far more packages than you installed, you are probably outside it.
- **Committing the key.** Add `.env` to `.gitignore` before the first commit, and revoke any key that was ever committed.
- **Printing the key.** Print whether it is set, never its value.
- **Forgetting to activate in a new terminal.** Each new terminal needs `source .venv/bin/activate` again.
- **No `requirements.txt`.** Without it nobody can rebuild your environment, including you in six months.

## FAQ

**Do I need a virtual environment for a small script?**
It is not required, but it takes seconds and prevents version conflicts later. Make it a habit.

**Where should I store keys for a deployed app?**
In the hosting platform's secret or environment settings, not in the repository. Each platform names this differently, so check its documentation.

**Is an environment variable secure?**
It keeps the key out of your code and history, which covers the common leak. Other programs run by the same user can read it, so it is not a defence against malware.

**Which Python version should I use?**
Any maintained version that your packages support. The lessons here were run on 3.13 and state what they were tested with.

**Can I share one key across projects?**
You can, but separate keys per project let you revoke one without breaking the others and show which project spent what.

## Key takeaways

- One virtual environment per project, and a `requirements.txt` to rebuild it.
- Keys live in environment variables or a git-ignored `.env`, never in source files.
- A key committed once is compromised. Revoke it.
- Run a setup check before you build.

## What to learn next

Previous: [The parts of an AI application](/paths/ai-engineer/ai-app-stack/). Next: [Your first API call](/paths/ai-engineer/first-api-call/).
