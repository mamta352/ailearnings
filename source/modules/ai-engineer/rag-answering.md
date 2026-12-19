---
title: "RAG Answering: Grounded Replies and I Do Not Know"
description: "Module 3, section 3: answer only from the retrieved chunks, show the source pages, and return a fixed line when the document is silent."
date: "2026-12-08"
slug: "rag-answering"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "15 min"
stack: ["Python", "LangChain", "Chroma"]
---

**After this section you can** answer a question from retrieved chunks, return the source pages, and make the system say "I do not know" when the document has no answer.

**Prerequisites:** [section 1](/paths/ai-engineer/rag-ingestion/) and [section 2](/paths/ai-engineer/rag-retrieval/). The code continues from them, so `retriever` and `format_docs` already exist.

**Tested with:** Python 3.13, `langchain` 1.5.2, `langchain-core` 1.9.2, `langchain-chroma` 1.2.0, `langchain-text-splitters` 1.2.0, `langchain-community` 0.4.2, `chromadb` 1.5.9, run on 2026-12-08. The code ran with fake embeddings and a fake chat model, so the structure, imports and retrieval code are verified. The calls to the OpenAI API were not run, so the example answers are not real model output. The "I do not know" example near the end was not run, because the fake model cannot show that behaviour. Run it against your own key before relying on it.

---

## The answer step

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

NO_ANSWER = "I do not have enough information to answer that."

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer only from the context below. If the context does not contain the answer, "
     f'reply exactly: "{NO_ANSWER}"\n\nContext:\n{{context}}'),
    ("human", "{question}"),
])
answer_chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0) | StrOutputParser()


def ask(question: str) -> dict:
    source_docs = retriever.invoke(question)
    if not source_docs:
        return {"answer": NO_ANSWER, "sources": []}
    answer = answer_chain.invoke({"context": format_docs(source_docs), "question": question})
    return {"answer": answer, "sources": [d.metadata.get("page", "?") for d in source_docs]}


result = ask("How many vacation days do full-time employees get?")
print(result["answer"], "| pages:", result["sources"])
```

Three details carry the weight. The prompt tells the model what to say when the context is silent, because without that rule it fills the gap from general knowledge. `ask` retrieves once and reuses the same chunks for the answer and the citations, so the pages you show are the pages the model saw. And the empty-results branch skips the model call entirely.

## Try it on a question the document does not answer

<!-- no-run: the fake model used for verification replies with a fixed line, so it cannot show this behaviour -->
```python
result = ask("What is the company policy on pets in the office?")
print(result["answer"])
```

A real model should return the fixed line here, but this is the behaviour to test, not to assume. With the fake model used to verify this page the reply is scripted, so the check that matters is the one you run with your own key: write questions the document does not cover and count how many return the fixed line. Section 4 gives you the exercise for it.

## FAQ

**Why does the answer sometimes ignore the document?**
Either the right chunk was not retrieved, or the prompt did not forbid outside knowledge. Check retrieval first in section 4, then the prompt.

**Why a fixed sentence for no answer?**
A fixed sentence is easy to test for. You can count how many out-of-scope questions return exactly that line.

**Are my documents sent to the model provider?**
The retrieved chunks are sent with the question. Check the provider's data terms, or use a model you host yourself, before indexing anything confidential.

## Key takeaways

- Tell the model exactly what to say when the context is silent.
- Retrieve once and reuse the chunks for the answer and the citations.
- Skip the model call when nothing was retrieved.

## What to learn next

Previous: [Retrieval](/paths/ai-engineer/rag-retrieval/). Next: [Measuring](/paths/ai-engineer/rag-measuring/).
