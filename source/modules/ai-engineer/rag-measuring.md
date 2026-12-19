---
title: "Measuring RAG: Hit Rate, Exercise and Common Mistakes"
description: "Module 3, section 4: check whether retrieval finds the right page before trusting any answer, then test the in-scope and out-of-scope questions."
date: "2026-12-08"
slug: "rag-measuring"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "25 min"
stack: ["Python", "LangChain", "Chroma"]
---

**After this section you can** measure whether retrieval finds the right page, and test both the questions the document answers and the ones it does not.

**Prerequisites:** the index from [section 1](/paths/ai-engineer/rag-ingestion/) and the `ask` function from [section 3](/paths/ai-engineer/rag-answering/).

**Tested with:** Python 3.13, `langchain` 1.5.2, `langchain-core` 1.9.2, `langchain-chroma` 1.2.0, `langchain-text-splitters` 1.2.0, `langchain-community` 0.4.2, `chromadb` 1.5.9, run on 2026-12-08. The code ran with fake embeddings and a fake chat model, so the structure, imports and retrieval code are verified. The calls to the OpenAI API were not run, so the example answers are not real model output. Run it against your own key before relying on it.

---

## Measure retrieval before you trust it

A wrong answer has two possible causes: retrieval did not find the right passage, or the model misused it. Check retrieval alone first, because it is cheap and needs no model call. Write questions whose answer you know sits on a particular page, then check that page is in the results.

```python
CHECKS = [
    ("How many vacation days do full-time employees get?", 0),
    ("What do part-time staff accrue?", 1),
    ("When does an expense need manager approval?", 2),
]


def retrieval_hit_rate(checks, k=4):
    hits = 0
    for question, expected_page in checks:
        pages = [d.metadata.get("page") for d in vectorstore.similarity_search(question, k=k)]
        if expected_page not in pages:
            print(f"MISS page {expected_page}: {question} -> got {pages}")
        else:
            hits += 1
    return hits / len(checks)


print("hit rate at k=4:", retrieval_hit_rate(CHECKS))
print("hit rate at k=1:", retrieval_hit_rate(CHECKS, k=1))
```

The hit rate at `k=1` is the stricter test: it asks whether the right page is the very first result. If a hit rate is low, change chunk size, add overlap, or try hybrid search before touching the prompt. A prompt cannot answer from a passage that was never retrieved.

## Exercise

1. Index one PDF you know well, such as a manual or a policy.
2. Write 10 questions it answers and note the page for each. Run `retrieval_hit_rate` on them.
3. Write 10 questions it does **not** answer, for example about a topic it never mentions.
4. Run `ask` on all 20.

**Check yourself:** every one of the 10 out-of-scope questions should return the `NO_ANSWER` line, and the pages in `sources` for the in-scope ones should include the page you noted. Write down how many of each you got right. A fast way to improve is to read the misses and change one thing at a time: chunk size, `k`, or the prompt.

## Common mistakes

- **Re-indexing on every start.** It repeats the embedding cost on every run. Index once, reload from disk.
- **Retrieving twice per question**, once for the sources and once inside the chain. The two result sets can differ, so the citations may not match what the model read. Retrieve once.
- **Testing only questions the document answers.** The "I do not know" path is half the product. Test it as much as the happy path.
- **Filtering on a short filename.** The PDF loader stores the full path in `metadata["source"]`, so a filter on `"handbook.pdf"` matches nothing. Use the exact stored value.
- **Judging the whole system by one answer.** Measure retrieval and answer quality separately, on a set of questions, not by eye on one.

## FAQ

**How big should a chunk be?**
There is no universal number. A few hundred characters keeps passages specific, and larger chunks keep more context. Test sizes on your own questions with the hit-rate check above.

**What is `k`?**
The number of chunks retrieved per question. A larger `k` is more likely to include the right passage and gives the model more text to read, which costs more and can distract it.

**Why does the answer sometimes ignore the document?**
Either the right chunk was not retrieved, or the prompt did not forbid outside knowledge. Check retrieval first with `retrieval_hit_rate`, then the prompt.

**Do I need a vector database?**
For a handful of documents, a local store such as Chroma is enough. A hosted vector database matters at larger scale or when many users query at once. [Vector Database Guide](/blog/vector-database-guide/) compares options.

**Can the model answer from images or tables in the PDF?**
Not with this pipeline. It only sees extracted text. Scanned pages need OCR first, and tables may need special handling.

**How do I keep sensitive documents private?**
The chunks you retrieve are sent to the model provider with the question. Check the provider's data terms, or use a model you host yourself, before indexing anything confidential.

## Key takeaways for the whole module

- Retrieval changes the order of work: find the passages first, then answer from them.
- Index once. Retrieve and answer on every question.
- Tell the model exactly what to say when the context is silent, and test that path.
- Retrieve once per question and reuse the chunks for the answer and the citations.
- Measure retrieval alone with questions whose source page you know.
- Change one thing at a time and re-run the same questions.

## Go deeper

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020), the paper that named the technique. Link checked 2026-12-08.
- [Lost in the Middle](https://arxiv.org/abs/2307.03172) (Liu et al., 2023), on how models use information placed in the middle of a long prompt. Link checked 2026-12-08.
- [Chroma documentation](https://docs.trychroma.com/), for persistence and filtering options in the store used here. Link checked 2026-12-08.

Reference posts for each step: [Build a RAG App](/blog/build-rag-app/), [RAG Architecture Guide](/blog/rag-architecture-guide/), [Hybrid Search RAG](/blog/hybrid-search-rag/), [RAG Evaluation](/blog/rag-evaluation/) and [Production RAG](/blog/production-rag/).

This was the last section of Module 3. Next module: [Agents and tools](/paths/ai-engineer/#module-4) (lesson planned).
