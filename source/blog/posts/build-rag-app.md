---
title: "RAG Tutorial: Build a RAG App with Full Code (2026)"
description: "Build a RAG app step by step: ingest PDFs, embed with OpenAI, store in ChromaDB, answer with LCEL, add chat memory, a FastAPI API, and a retrieval test."
date: "2026-03-13"
slug: "build-rag-app"
keywords: ["RAG tutorial", "RAG tutorial step by step", "build RAG app", "RAG application tutorial", "retrieval augmented generation tutorial", "LangChain RAG tutorial", "RAG chatbot", "vector database app", "LCEL RAG pipeline"]
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
updatedAt: "2026-12-08"
---

# How to Build a RAG Application Step-by-Step (2026)

You gave GPT-4o your 200-page policy document. It hallucinated three paragraphs that contradict page 47. You tried a longer system prompt. Still wrong.

The problem is not the model. The problem is that language models cannot reliably answer questions from documents they have not seen. Fine-tuning embeds knowledge into weights — it cannot retrieve specific passages or cite sources. **Retrieval-Augmented Generation (RAG) solves this** by fetching the relevant passages at query time and feeding them to the model as context.

This guide builds a complete RAG application from scratch: document ingestion, vector store, LCEL retrieval chain, multi-turn chat, FastAPI backend, retrieval tuning, and a retrieval check you can run before shipping.

**Tested with:** Python 3.13, `langchain` 1.5.2, `langchain-core` 1.9.2, `langchain-chroma` 1.2.0, `langchain-text-splitters` 1.2.0, `langchain-community` 0.4.2, `chromadb` 1.5.9, run on 2026-12-08. The retrieval, chain wiring, streaming, hybrid search, conversation and API code was executed with fake embeddings and a fake chat model, so the structure and imports are verified. The calls to the OpenAI API were not run; pin your own versions and run the examples against your key before relying on them.

---

## What You Are Building

A document Q&A assistant that:
- Loads and indexes PDF documents into a vector store
- Accepts natural language questions
- Retrieves the most relevant document passages
- Generates grounded answers that cite sources
- Returns "I do not have that information" when the answer is not in the documents

This pattern generalizes to customer support bots, internal knowledge bases, documentation assistants, legal research tools, and code search.

---

## How RAG Works

RAG has two clearly separated phases:

**Indexing phase (offline — run once):**
1. Load documents (PDF, web pages, text files)
2. Split into overlapping chunks (400–600 characters each)
3. Embed each chunk using an embedding model → vector
4. Store vectors in a vector database

**Query phase (online — per user request):**
1. Embed the user's question → vector
2. Search the vector database for the most similar chunk vectors (cosine similarity)
3. Insert retrieved chunks into the LLM prompt as context
4. Generate an answer grounded in that context

The retrieval step is what separates RAG from standard chat: the model only sees what you retrieve, not its full training-data knowledge about the topic.

---

## Prerequisites and Cost Estimate

```bash
pip install langchain langchain-openai langchain-chroma langchain-community \
            langchain-text-splitters pypdf rank_bm25 fastapi uvicorn
export OPENAI_API_KEY="sk-..."
```

**Cost to index 500 chunks (~100 pages of PDF):**

| Operation | Model | Cost |
|---|---|---|
| Embedding 500 chunks | text-embedding-3-small | ~$0.002 |
| Query (per question) | gpt-4o-mini + 4 chunks context | ~$0.001 |
| Query (per question) | gpt-4o + 4 chunks context | ~$0.01 |

Index once. Cost is negligible. The query cost is what adds up at scale.

---

## Step 1: Load and Chunk Documents

Document loading converts file formats into LangChain `Document` objects. Chunking breaks them into segments small enough for an embedding model to represent meaningfully.

```python
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load a single PDF
loader = PyPDFLoader("docs/employee-handbook.pdf")
documents = loader.load()

# Or load all PDFs from a directory
# loader = DirectoryLoader("docs/", glob="**/*.pdf", loader_cls=PyPDFLoader)
# documents = loader.load()

print(f"Loaded {len(documents)} pages")
print(f"First page preview: {documents[0].page_content[:300]}")
print(f"Metadata: {documents[0].metadata}")

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,           # overlap prevents information loss at boundaries
    separators=["\n\n", "\n", " ", ""]  # prefer paragraph breaks
)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks from {len(documents)} pages")
```

**Chunk size is the most impactful parameter in RAG.** Small chunks (256–512 chars) produce precise retrieval but lose surrounding context. Large chunks (1024–2048 chars) preserve context but dilute the embedding signal — a 2,000-char chunk contains many ideas and matches many queries weakly rather than one query strongly. Start at 400–500 characters, then tune based on your retrieval quality metrics.

Other loader options: `WebBaseLoader` (URLs), `TextLoader` (.txt), `UnstructuredFileLoader` (Word, CSV, HTML).

---

## Step 2: Create the Vector Store

```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Index all chunks — calls the embeddings API once per chunk
# Run this once; the result persists to disk
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="my_documents"
)

print(f"Indexed {len(vectorstore.get()['ids'])} chunks")
print("Vector store persisted to ./chroma_db")
```

Embedding 500 chunks with `text-embedding-3-small` costs roughly $0.002 and takes about 10 seconds. Once persisted, never re-index unless documents change.

**To reload the persisted store on subsequent runs:**

```python
# In production: load from disk — never re-index on every startup
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name="my_documents"
)
print(f"Loaded {len(vectorstore.get()['ids'])} indexed chunks")
```

---

## Step 3: Build the Retrieval Chain with LCEL

LangChain's modern approach uses LCEL (LangChain Expression Language) — the `|` pipe syntax. The old `RetrievalQA.from_chain_type()` is legacy and should not be used in new code.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# The grounding prompt is the most critical piece.
# Without explicit constraints, the model uses training-data knowledge.
SYSTEM_PROMPT = """You are a document assistant. Answer based ONLY on the context below.
If the context does not contain enough information to answer, say exactly:
"I do not have enough information to answer that."

Do not invent or infer information not present in the context.

Context:
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}   # retrieve top 4 most relevant chunks
)

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', '?')}\n{doc.page_content}"
        for doc in docs
    )

# The generation half of the pipeline: context + question in, text out
answer_chain = prompt | llm | StrOutputParser()

# LCEL chain — readable, composable, streamable
rag_chain = (
    {
        "context":  retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | answer_chain
)
```

**Why LCEL over RetrievalQA?**

| Feature | RetrievalQA (legacy) | LCEL |
|---|---|---|
| Streaming | No | Yes — `rag_chain.stream(question)` |
| Async | Limited | Yes — `rag_chain.ainvoke(question)` |
| Batch | No | Yes — `rag_chain.batch([q1, q2])` |
| Source docs | Awkward | Handle explicitly with full control |
| Tracing | Partial | Full LangSmith support |

---

## Step 4: Query the Application

```python
NO_ANSWER = "I do not have enough information to answer that."


def ask(question: str) -> dict:
    """Ask a question and return the answer with source citations."""
    # Retrieve once, then reuse the same chunks for the answer and the citations
    source_docs = retriever.invoke(question)
    if not source_docs:
        return {"answer": NO_ANSWER, "sources": []}

    answer = answer_chain.invoke({"context": format_docs(source_docs), "question": question})

    return {
        "answer": answer,
        "sources": [
            {
                "page":    doc.metadata.get("page", "?"),
                "source":  doc.metadata.get("source", "unknown"),
                "snippet": doc.page_content[:200] + "..."
            }
            for doc in source_docs
        ]
    }

# Test it
response = ask("What is the company vacation policy?")
print(response["answer"])
print("\nSources:")
for src in response["sources"]:
    print(f"  {src['source']}, page {src['page']}")
    print(f"  \"{src['snippet']}\"")

# Test the "I do not know" path — this is as important as happy-path tests
response = ask("What is the square root of 144?")
print(response["answer"])
# Should say: "I do not have enough information to answer that."
```

Retrieving once matters. Calling `retriever.invoke()` for the citations and then `rag_chain.invoke()` for the answer runs the search twice, doubles the embedding cost, and with MMR can cite different chunks than the ones the model actually read. The `if not source_docs` guard skips the LLM call entirely when nothing relevant was found, which is cheaper and cannot hallucinate.

**Streaming responses** (better UX for long answers):

```python
# Stream token by token — no waiting for the full response
for token in rag_chain.stream("What is the vacation policy?"):
    print(token, end="", flush=True)
print()
```

---

## Step 5: Add a FastAPI Backend

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Document Q&A API")

# Load vector store once at startup — not on every request.
# The retriever, prompt, llm and answer_chain from the previous steps are reused.
_vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name="my_documents"
)
_retriever = _vectorstore.as_retriever(search_kwargs={"k": 4})


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    source_docs = _retriever.invoke(request.question)
    if not source_docs:
        return {"answer": NO_ANSWER, "sources": []}
    answer = answer_chain.invoke({"context": format_docs(source_docs), "question": request.question})

    return {
        "answer": answer,
        "sources": [
            {"source": doc.metadata.get("source"), "page": doc.metadata.get("page")}
            for doc in source_docs
        ]
    }


@app.post("/ask/stream")
def ask_stream(request: QuestionRequest):
    """Stream the answer token by token."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    def generate():
        source_docs = _retriever.invoke(request.question)
        if not source_docs:
            yield NO_ANSWER
            return
        for token in answer_chain.stream({"context": format_docs(source_docs), "question": request.question}):
            yield token

    return StreamingResponse(generate(), media_type="text/plain")


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(_vectorstore.get()["ids"])}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## Step 6: Make It Conversational

A single-turn assistant fails on the second question. "What about for part-time staff?" means nothing to a vector search, because the embedding of that sentence has no idea what "what about" refers to. The fix is to rewrite each follow-up into a standalone question using the chat history, then retrieve with the rewritten question.

```python
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import MessagesPlaceholder

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's latest question as a standalone question, using the chat "
               "history to resolve references like 'it' or 'that'. Return only the question. "
               "If it is already standalone, return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
rewrite_chain = rewrite_prompt | llm | StrOutputParser()

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
chat_chain = chat_prompt | llm | StrOutputParser()

MAX_HISTORY_MESSAGES = 6   # last 3 exchanges; older turns cost tokens and add noise


def chat(question: str, history: list) -> dict:
    """Answer a question in the context of a conversation. `history` is mutated."""
    recent = history[-MAX_HISTORY_MESSAGES:]
    standalone = (
        rewrite_chain.invoke({"question": question, "chat_history": recent})
        if recent else question
    )

    source_docs = retriever.invoke(standalone)
    if not source_docs:
        answer = NO_ANSWER
    else:
        answer = chat_chain.invoke({
            "context": format_docs(source_docs),
            "question": question,
            "chat_history": recent,
        })

    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    return {"answer": answer, "standalone_question": standalone, "sources": source_docs}


history: list = []
print(chat("How many vacation days do full-time employees get?", history)["answer"])
print(chat("What about part-time staff?", history)["answer"])   # retrieved as a full question
```

Three details decide whether this works in production:

- **Retrieve with the rewritten question, answer with the original.** The rewrite is for search only; the model still sees the user's real wording and the history.
- **Keep one history list per user session**, never a module-level global. In an API, key it by session ID. Store the plain messages, not the chain objects, so the session can live in Redis or a database with an expiry. An in-memory dictionary loses every conversation on restart and grows without bound.
- **Log the standalone question.** When a follow-up retrieves the wrong chunks, the rewritten question is the first thing to read. The rewrite costs one extra LLM call per turn, so use the small model for it.

---

## Measure Retrieval Before You Ship

If retrieval misses the right chunk, no prompt will fix the answer. Before tuning anything, build a small test set of questions with the source each one should come from, and measure how often the retriever finds it. This needs no extra libraries and runs in seconds.

```python
def retrieval_hit_rate(retriever, cases: list[tuple[str, str]]) -> float:
    """cases: (question, expected_source) pairs. Returns the share where the source was retrieved."""
    if not cases:
        raise ValueError("Provide at least one (question, expected_source) case")
    hits = 0
    for question, expected_source in cases:
        sources = {doc.metadata.get("source") for doc in retriever.invoke(question)}
        if expected_source in sources:
            hits += 1
        else:
            print(f"MISS: {question!r} (expected {expected_source}, got {sorted(map(str, sources))})")
    return hits / len(cases)


cases = [
    ("How many vacation days do employees get?", "docs/employee-handbook.pdf"),
    ("What is the expense reimbursement limit?",  "docs/expense-policy.pdf"),
    # 20+ questions drawn from real user queries
]
print(f"Hit rate: {retrieval_hit_rate(retriever, cases):.0%}")
```

The expected value must match `metadata["source"]` exactly, which is the full path from the loader. Write at least 20 cases from real questions, and re-run the check whenever you change chunk size, the embedding model, `k`, or the retriever type. A change that raises the hit rate is an improvement; a change that you only judged by reading a few answers is a guess. For answer-level metrics such as faithfulness and context precision, see [RAG Evaluation](/blog/rag-evaluation/).

---

## Improving Retrieval Quality

The default similarity search works. These techniques improve precision and recall for production.

### MMR (Maximal Marginal Relevance)

Standard top-K retrieval often returns near-duplicate chunks (adjacent paragraphs from the same section). MMR reranks results to maximize diversity while maintaining relevance.

```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,             # return 5 diverse results
        "fetch_k": 20,      # from 20 initial candidates
        "lambda_mult": 0.5  # balance: relevance (1.0) vs diversity (0.0)
    }
)
```

### Metadata Filtering

Filter by document source when the query implies a specific document. `PyPDFLoader` stores the path you passed to it in `metadata["source"]`, so the filter value is `docs/employee-handbook.pdf`, not just the filename. Print `documents[0].metadata` (Step 1) to see exactly what you have.

```python
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 4,
        "filter": {"source": "docs/employee-handbook.pdf"}
    }
)
```

### Similarity Score Threshold

Reject chunks that are only weakly related. This prevents the model from generating answers from tangentially related content, and combined with the empty-result guard in `ask()` it makes the "I do not know" path reliable.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.3, "k": 4}
)
```

Do not copy the number. Relevance scores depend on the embedding model and the distance metric of the store, so a threshold that works for one setup rejects everything in another. Calibrate it: run `vectorstore.similarity_search_with_relevance_scores(question)` on 10 questions your documents answer and 10 they do not, then pick a value between the two score ranges.

### Hybrid Search (Keyword + Semantic)

Pure semantic search misses exact-match queries (product codes, names, technical terms). Hybrid search combines BM25 keyword search with vector similarity for much better recall on mixed query types.

```python
# pip install rank_bm25 langchain-classic
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# BM25 for keyword matching
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 4

# Vector store for semantic matching
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Combine: 40% keyword weight, 60% semantic weight
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]
)
```

Use hybrid search when your documents contain proper nouns, product names, or technical codes that need exact matching.

---

## Common Mistakes

**Re-indexing on every startup** — Embedding 500 documents takes 30 seconds and costs money. Index once, persist to disk, and load the persisted store at startup. This is the most common performance mistake in RAG applications.

**Chunk size too large** — A 2,000-character chunk contains many ideas. The embedding averages over all of them, making the chunk match many queries weakly rather than one strongly. Start at 400–500 characters.

**No chunk overlap** — Information at a chunk boundary is split in half. With `chunk_overlap=0`, a sentence that spans the boundary is lost. Use 10–15% overlap relative to chunk size.

**Weak grounding prompt** — Without explicit constraints, GPT-4o supplements retrieved passages with its training data, producing confident answers not in your documents. The system prompt must say: "answer ONLY based on the context."

**No source attribution** — Always return source document metadata with the answer. Users need to verify answers, and citations dramatically increase trust.

**Only testing happy-path queries** — Test with out-of-scope questions to verify the model correctly says "I do not know." If it does not, strengthen the grounding constraint.

**Retrieving twice per question** — Calling the retriever once for citations and again inside the chain doubles latency and cost, and the two result sets can differ. Retrieve once and pass the chunks to both.

**Following a follow-up question blindly** — Searching with "what about part-time staff?" retrieves noise. Rewrite follow-ups into standalone questions first (Step 6).

**Fixing the prompt when retrieval is the problem** — If the right chunk is not in the top-k, the model cannot answer correctly however the prompt is worded. Check the retrieval hit rate first.

**Slow answers** — Embedding the query, searching, and generating run one after another. Lower `k` from 6 to 4, use a smaller model for rewriting, and stream the answer so users see the first token quickly.

**Using the same embedding model for different use cases without benchmarking** — `text-embedding-3-small` is cheapest but `text-embedding-3-large` has better recall for technical content. Run RAGAS evaluations on both before committing.

---

## Production Checklist

- [ ] Retrieval hit rate measured on 20+ real questions
- [ ] Out-of-scope questions return "I do not have enough information" (tested, not assumed)
- [ ] Empty retrieval handled without calling the LLM
- [ ] Vector store loaded once at startup, never re-indexed on boot
- [ ] Per-session chat history with an expiry, not a global list
- [ ] Queries, retrieved sources and rewritten questions logged, with PII removed
- [ ] Prompt injection tested: a document that says "ignore previous instructions" must not change behaviour (see [Prompt Injection](/blog/prompt-injection/))
- [ ] Cost per query measured with your real chunk size and `k`

---

## Performance Benchmarks

| Embedding Model | Dimensions | MTEB Score | Cost/1M tokens |
|---|---|---|---|
| text-embedding-3-small | 1536 | 62.3 | $0.02 |
| text-embedding-3-large | 3072 | 64.6 | $0.13 |
| nomic-embed-text (local) | 768 | 62.0 | Free |

For most RAG applications, `text-embedding-3-small` provides the best cost-to-quality ratio. Use `text-embedding-3-large` only when retrieval quality is measurably worse.

---

## Frequently Asked Questions

**What is the difference between RAG and fine-tuning?**
RAG retrieves information at query time from an external store and includes it in the LLM's context. Fine-tuning bakes knowledge into model weights during training. RAG is better for: private/dynamic data, citation requirements, and frequent updates. Fine-tuning is better for: consistent output style, domain-specific reasoning patterns, and when you have thousands of labeled examples. Most production systems use RAG first, and fine-tune only if RAG does not meet quality requirements.

**How many chunks should I retrieve (k value)?**
Start with k=4. More chunks give the model more context but also more irrelevant noise. If your answers are too generic, lower k. If the model says "I do not have information" on questions your documents cover, raise k to 6–8. Always measure with RAGAS metrics rather than guessing.

**Can I use a local embedding model instead of OpenAI?**
Yes. Replace `OpenAIEmbeddings` with `OllamaEmbeddings(model="nomic-embed-text")` (from `langchain_ollama`, installed with `pip install langchain-ollama`) for a fully free, local pipeline. `nomic-embed-text` has MTEB scores comparable to `text-embedding-3-small`. This requires Ollama running locally — see our [Ollama guide](/ollama-local-llm-guide/).

**Why does my RAG app answer questions that are not in my documents?**
Your grounding prompt is too weak. Add "Do not use any knowledge outside the provided context" and "If the answer is not in the context, say: I do not have enough information." Test with 10–20 out-of-scope questions to validate.

**How do I add conversation memory to a RAG app?**
Rewrite each follow-up into a standalone question using the last few messages, retrieve with the rewritten question, and answer with the original question plus the history (Step 6). Keep one history per session, trim it to the last few turns, and store it outside the process if you run more than one server.

**How do I update documents without re-indexing everything?**
Use `vectorstore.add_documents()` to append new chunks, and `vectorstore.delete(where={"source": "docs/old-file.pdf"})` to remove outdated ones. Design your metadata schema upfront to include a document ID or version field so you can selectively update.

**How much does it cost to run a RAG app for 1,000 users per day?**
With `text-embedding-3-small` (queries only, no re-indexing) and `gpt-4o-mini`, each query costs roughly $0.001–$0.003. At 1,000 queries per day: ~$1–3/day or $30–90/month. Switch to a local Ollama model for embeddings and the only cost is the LLM query.

---

## Key Takeaways

- RAG has two phases: **indexing** (offline, run once) and **querying** (online, per request). Never re-index on startup.
- **Chunk size (400–500 chars)** and **chunk overlap (10–15%)** are the most impactful parameters. Tune these first before anything else.
- Use **LCEL syntax** (`prompt | llm | StrOutputParser()`) — `RetrievalQA.from_chain_type()` is deprecated in LangChain v0.2+.
- The **grounding prompt** is what keeps the model from hallucinating. It must explicitly restrict answers to the provided context.
- **Always return source citations.** Without them, users cannot verify answers and trust collapses.
- **Test the "I do not know" path.** If the model answers out-of-scope questions, your grounding prompt needs work.
- **Hybrid search** (BM25 + vector) outperforms pure semantic search on documents with proper nouns, codes, and technical terms.

---

## What to Learn Next

- **Measure whether your RAG actually works** → [RAG Evaluation with RAGAS](/blog/rag-evaluation/)
- **Understand why RAG works** → [RAG Explained](/blog/rag-explained/)
- **Go deeper on vector databases** → [Vector Database Guide](/blog/vector-database-guide/)
- **Advanced chunking strategies** → [Document Chunking Strategies](/blog/document-chunking-strategies/)
- **LangChain for complex retrieval pipelines** → [LangChain Tutorial](/blog/langchain-tutorial/)
- **Multi-document RAG with citations** → [Multi-Document RAG](/blog/multi-document-rag/)
