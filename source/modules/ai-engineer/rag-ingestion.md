---
title: "RAG Ingestion: Load, Chunk and Embed a PDF"
description: "Module 3, section 1: turn a PDF into chunks with page numbers, embed them once, and save the index so later runs do not pay for embedding again."
date: "2026-12-08"
slug: "rag-ingestion"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "15 min"
stack: ["Python", "LangChain", "Chroma"]
---

**After this section you can** load a PDF with page numbers kept, split it into chunks, embed them and save the index to disk.

**Prerequisites:** a working Python setup and an API call to a model ([Module 1](/paths/ai-engineer/#module-1)).

**Tested with:** Python 3.13, `langchain` 1.5.2, `langchain-core` 1.9.2, `langchain-chroma` 1.2.0, `langchain-text-splitters` 1.2.0, `langchain-community` 0.4.2, `chromadb` 1.5.9, run on 2026-12-08. The code ran with fake embeddings and a fake chat model, so the structure, imports and retrieval code are verified. The calls to the OpenAI API were not run, so the example answers are not real model output. Run it against your own key before relying on it.

---

## The problem

You paste a 200-page policy document into a chat and ask how many vacation days new hires get. The model answers confidently with a number that contradicts page 47. It never read page 47: the document did not fit, or the model skimmed it, or the answer came from its general knowledge of other companies.

Retrieval fixes this by changing the order of work. First find the few passages that bear on the question. Then ask the model to answer from those passages only, and to show which ones it used.

## The idea in five steps

1. **Load** the document into text, keeping the page number with each piece.
2. **Chunk** it into passages small enough to be specific and large enough to make sense alone.
3. **Embed** each chunk: turn it into a list of numbers so that passages with similar meaning end up close together.
4. **Retrieve**: embed the question the same way and fetch the nearest chunks.
5. **Answer** from those chunks only, with a rule for what to say when they do not contain the answer.

Steps 1 to 3 run once per document. Steps 4 and 5 run on every question. Keeping them apart is what makes the system fast and cheap to run.

## Step 1 and 2: load and chunk

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

documents = PyPDFLoader("docs/employee-handbook.pdf").load()
print(f"Loaded {len(documents)} pages; metadata: {documents[0].metadata}")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(f"{len(chunks)} chunks from {len(documents)} pages")
```

`chunk_size` is measured in characters here. Overlap repeats a little text at each boundary so a sentence cut in half is still whole in one of the two chunks. Chunk size is the setting most worth experimenting with; [Document Chunking Strategies](/blog/document-chunking-strategies/) goes through the options.

## Step 3: embed and store

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="handbook",
)
print(f"Indexed {len(vectorstore.get()['ids'])} chunks")
```

Embedding calls the provider once per chunk batch and costs money, so do it once and reload the saved store on later runs. To reload, construct `Chroma(persist_directory=..., embedding_function=embeddings, collection_name="handbook")` instead of calling `from_documents`.

## FAQ

**How big should a chunk be?**
There is no universal number. A few hundred characters keeps passages specific, and larger chunks keep more context. Section 4 shows how to test sizes on your own questions.

**Why embed once and save the index?**
Each embedding call goes to the provider and costs money. Reloading the saved store on later runs avoids paying for the same chunks twice.

**Can this read scanned pages or tables?**
Not with this loader. It only sees extracted text, so scanned pages need OCR first and tables may need special handling.

## Key takeaways

- Keep the page number with every chunk, because the citations in section 3 depend on it.
- Chunk size is the setting most worth experimenting with. Section 4 shows how to measure it.
- Embed once and reload from disk on later runs.

## What to learn next

Next: [Retrieval](/paths/ai-engineer/rag-retrieval/), where you search the index you just built.
