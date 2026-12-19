---
title: "RAG Retrieval: Find the Right Chunks"
description: "Module 3, section 2: search the index for the chunks closest to a question, choose k, and keep the pages so answers can cite them."
date: "2026-12-08"
slug: "rag-retrieval"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "10 min"
stack: ["Python", "LangChain", "Chroma"]
---

**After this section you can** fetch the chunks that bear on a question, change how many come back, and format them with their page numbers.

**Prerequisites:** the index from [section 1](/paths/ai-engineer/rag-ingestion/). The code below continues from it, so `vectorstore` already exists.

**Tested with:** Python 3.13, `langchain` 1.5.2, `langchain-core` 1.9.2, `langchain-chroma` 1.2.0, `langchain-text-splitters` 1.2.0, `langchain-community` 0.4.2, `chromadb` 1.5.9, run on 2026-12-08. The code ran with fake embeddings and a fake chat model, so the structure, imports and retrieval code are verified. The calls to the OpenAI API were not run, so the example answers are not real model output. Run it against your own key before relying on it.

---

## Search the index

Retrieval embeds the question the same way the chunks were embedded, then returns the nearest chunks. A retriever wraps that search, and `k` sets how many chunks it returns.

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

question = "How many vacation days do full-time employees get?"
docs = retriever.invoke(question)
for d in docs:
    print("page", d.metadata.get("page", "?"), "|", d.page_content[:70].replace("\n", " "))
```

## Choose k

A larger `k` is more likely to include the right passage and gives the model more text to read, which costs more and can distract it. Compare a strict and a generous setting on the same question:

```python
for k in (1, 4):
    pages = [d.metadata.get("page") for d in vectorstore.similarity_search(question, k=k)]
    print(f"k={k} -> pages {pages}")
```

Section 4 turns this comparison into a number you can track across many questions.

## Keep the pages with the text

The model needs the passages, and you need to show the reader where each came from. Put the page in front of each chunk when you build the context:

```python
def format_docs(docs):
    return "\n\n---\n\n".join(f"Page {d.metadata.get('page', '?')}:\n{d.page_content}" for d in docs)


print(format_docs(retriever.invoke(question))[:200])
```

Retrieve once per question and reuse the result, both for the context and for the citations. If you search a second time inside the answer step, the two result sets can differ and the pages you show may not be the pages the model read.

## FAQ

**What does k mean?**
The number of chunks returned per question. More chunks make it likelier the right one is included, and give the model more to read.

**Why does the retriever return chunks that look unrelated?**
It returns the nearest chunks even when none is close. That is why the answer step needs a rule for what to say when the context does not answer the question.

**Do I need a vector database for this?**
For a handful of documents a local store such as Chroma is enough. [Vector Database Guide](/blog/vector-database-guide/) compares hosted options.

## Key takeaways

- Retrieval is a nearest-neighbour search over the chunk embeddings.
- `k` trades the chance of finding the passage against the cost and noise of extra text.
- Format the context with page numbers, and retrieve only once per question.

## What to learn next

Previous: [Ingestion](/paths/ai-engineer/rag-ingestion/). Next: [Answering](/paths/ai-engineer/rag-answering/).
