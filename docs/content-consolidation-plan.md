# Blog Consolidation Plan

Goal: fewer, stronger posts. Today the blog has 134 pages, most of them covering the same topic 2 to 6 times. Search engines split ranking across the duplicates and readers cannot tell which post to read. This plan merges duplicates into one post per topic, redirects the removed URLs, and then fills the real gaps (Phase 11 in `CLAUDE.md`).

Result: 134 → ~91 posts after consolidation (43 removed via merge + redirect), then ~10–15 new posts from Phase 11.

## Principles

1. **Merge, never just delete.** Every removed post's unique sections, code, and FAQs are folded into the kept post first.
2. **Every removed URL redirects** to its kept post. No URL becomes a 404.
3. **Keep the URL that has search history.** When none has data, keep the most complete post.
4. **One cluster per PR**, so each batch can be reviewed and reverted on its own.
5. **No cuts on stale data.** GSC data in `seo-master.json` covers 2025-12-26 to 2026-03-26; most posts were published 2026-03-09 to 2026-03-15, so "0 impressions" means "never measured", not "failed".

## Phase 0 — Prerequisites (one PR)

| # | Task | Why |
|---|---|---|
| 0.1 | Add `source/service-account.json`, run `npm run seo:master` | Fresh GSC data before any cut. If a "remove" post now has meaningful traffic, swap it to "keep" or make it the merge target. |
| 0.2 | Fix slug collision: `blog/posts/how-llms-work.md` and `blog/roadmap-guides/how-llms-work.md` both use slug `how-llms-work` with the same title. Keep `posts/` (newer, 1,755 words), fold anything unique from the roadmap guide in, delete the roadmap-guide file. | One overwrites the other at build time today. |
| 0.3 | Add `source/redirects.json` (`{ "from-slug": "/target/path/" }`) and `source/scripts/create-redirect-pages.js` that writes `blog/<from>/index.html` with `<link rel="canonical">` to the target, `<meta http-equiv="refresh" content="0; url=...">`, and a JS fallback. No `noindex` (it would conflict with the canonical signal). | `create-noindex-pages.js` hard-codes the redirect and canonical to `/`, which is wrong for merges. GitHub Pages has no server 301; meta refresh 0 + canonical is the closest equivalent. |
| 0.4 | Add `source/scripts/check-links.js`: every internal `/blog/<slug>/` link in markdown, `app.jsx`, and `generate-static.js` must point to an existing post or landing page, never to a redirect; no redirect may target another redirect. Fail with a list of offenders. | Prevents redirect chains and stale internal links. 205 internal links currently point at slugs this plan removes. |
| 0.5 | Confirm `generate-sitemap.js` and `generate-content-data.js` drop deleted markdown, and that `generate-blog.js` does not overwrite redirect stubs. | Removed posts must leave the sitemap and the `/blog/` listing. |
| 0.6 | Add `npm run generate:redirects` and run it inside `generate:all`. | Redirect stubs survive a full rebuild. |

## Per-cluster procedure (Phases 1–N)

For each cluster:

1. Read every post in the cluster. List unique sections, code samples, tables, FAQs.
2. Rewrite the kept post using the 6-step content strategy in `CLAUDE.md`, folding in unique material. Remove repetition. Keep the slug; keep the title unless GSC queries suggest a better one.
3. Replace internal links to removed slugs with the kept slug (markdown, `app.jsx`, `generate-static.js`, `paths/`, `projects/`).
4. Delete removed markdown files; add their slugs to `redirects.json`.
5. Remove their entries from `seo-master.json`; update the kept entry's title/description (no contractions).
6. Regenerate: `generate:content-data`, `generate:blog`, `generate:redirects`, `generate:sitemap`; run `check-links.js`.
7. Verify: open each removed URL locally → lands on the target; kept post renders; `/blog/` listing has no removed posts; sitemap has no removed URLs.
8. PR for review. After deploy, request indexing for the kept URL in GSC.

## Cluster map

Order = by GSC impressions of the cluster (highest first). RAG is the pilot because its keeper (`build-rag-app`) is already upgraded.

### Phase 1 (pilot) — RAG

| Remove | → Merge into |
|---|---|
| rag-tutorial, rag-tutorial-step-by-step, langchain-rag-tutorial, rag-chatbot | `build-rag-app` |
| context-window-rag | `rag-explained` |
| rag-system-architecture | `rag-architecture-guide` |
| production-rag-best-practices | `production-rag` |
| rag-chunking-strategies | `document-chunking-strategies` (70 impr.) |

Keep: build-rag-app, rag-explained, rag-architecture-guide, production-rag, document-chunking-strategies, hybrid-search-rag, multi-document-rag (175 impr.), rag-evaluation (562 impr.), rag-vs-finetuning, granite-docling-pdf-to-markdown.

### Phase 2 — Prompt engineering

| Remove | → Merge into |
|---|---|
| prompt-engineering-guide (59 impr.), prompt-engineering-best-practices, prompt-engineering-examples, prompt-engineering-mistakes | `prompt-engineering-techniques` (992 impr.) |
| few-shot-vs-zero-shot | `few-shot-prompting-explained` |

Keep: prompt-engineering-techniques, advanced-prompt-engineering, chain-of-thought-prompting, few-shot-prompting-explained, role-prompting, system-prompts-guide, prompt-templates, prompt-injection.

### Phase 3 — LLMs and models

| Remove | → Merge into |
|---|---|
| open-source-llm-guide, open-source-llm-comparison, open-vs-closed-llm | `open-source-llms-guide` (514 impr.) |

Keep: how-llms-work, transformer-architecture-explained, attention-mechanism-explained, llm-benchmarks, llm-evaluation, open-source-llms-guide, amazon-ergo-open-weights-llm-guide.

### Phase 4 — Fine-tuning

| Remove | → Merge into |
|---|---|
| llm-fine-tuning-guide, fine-tune-open-source-llm | `fine-tuning-llms-guide` (212 impr., 4 clicks) |
| lora-fine-tuning-explained, full-vs-lora | `lora-fine-tuning-tutorial` |

Keep: fine-tuning-llms-guide, lora-fine-tuning-tutorial, qlora-explained, instruction-tuning, finetuning-datasets, huggingface-training, rlhf-guide, synthetic-data-llm, model-distillation, distributed-llm-training.

### Phase 5 — APIs and SDKs

| Remove | → Merge into |
|---|---|
| openai-python-client-guide | `openai-api-complete-guide` (169 impr.) |
| openai-api-tutorial (blog copy; already canonical to the landing page) | `/openai-api-tutorial/` |

Keep: openai-api-complete-guide, anthropic-api-tutorial, gemini-api-tutorial, llm-api-guide, llm-api-errors, llm-rate-limits, llm-streaming, llm-api-cost-optimization, openai-langchain.

### Phase 6 — AI agents

| Remove | → Merge into |
|---|---|
| ai-agents-guide, ai-agents-tutorial, ai-agent-fundamentals, building-ai-agents-guide, autonomous-agents | `build-ai-agents` |
| ai-agent-evaluation | `agent-evaluation` |
| agent-tools, tool-use-and-function-calling | `llm-function-calling` |

Keep: build-ai-agents, ai-agent-architecture, agent-memory, agent-planning, agent-framework-comparison, agent-evaluation, multi-agent-systems, langchain-agents, llm-function-calling, train-multi-agent-llm-reinforcement-learning.

### Phase 7 — Vector DBs and embeddings

| Remove | → Merge into |
|---|---|
| vector-database-explained | `vector-database-guide` |
| semantic-search-vector, semantic-search-explained | `vector-search-explained` |

Keep: vector-database-guide, vector-search-explained, vector-database-comparison, embeddings-explained, embedding-model-comparison, ann-algorithms, vector-indexing, vector-database-scaling, vector-vs-keyword-search, vector-vs-relational-db, vector-recommendation-systems. Check during merge whether `vector-indexing` duplicates `ann-algorithms`.

### Phase 8 — Local LLMs

| Remove | → Merge into |
|---|---|
| local-ai-development, working-with-local-llms | `run-llms-locally` |

Keep: run-llms-locally, ollama-tutorial, gguf-models, llm-quantization, llm-hardware-guide, api-vs-local-llm, llm-inference-and-serving.

### Phase 9 — Roadmaps, career, LangChain

| Remove | → Redirect to |
|---|---|
| ai-roadmap-for-developers (blog copy), ai-learning-roadmap | `/ai-roadmap-for-developers/` landing |
| machine-learning-roadmap (blog copy) | `/machine-learning-roadmap/` landing |
| how-to-become-ai-engineer | `/paths/ai-engineer/` |
| langchain-tutorial (blog copy; already canonical to the landing page), langchain-tutorial-complete | `/langchain-tutorial/` landing |

Merge unique content into the landing component in `app.jsx` where it adds value.

### Phase 10 — ML fundamentals

| Remove | → Merge into |
|---|---|
| python-for-machine-learning | `python-for-ai-complete-guide` (42 impr., 2 clicks) |

Keep: machine-learning-basics-for-developers, supervised-learning-guide, feature-engineering-guide, model-evaluation-and-metrics, python-for-ai-complete-guide, deep-learning-fundamentals, neural-networks-from-scratch, pytorch-for-ai-developers, linear-algebra-for-ai, statistics-for-machine-learning, ml-project-workflow, ai-foundations-for-developers.

### Not touched

build-ai-app, building-ai-chatbots, ai-application-architecture, deploying-ai-applications, ai-tools-for-developers (93 impr.), this-week-in-ai-2026-12-04.

## After consolidation — new content

Work the new posts listed under Phases 1, 2, and 11 of the phase plan in `CLAUDE.md`, starting with Phase 11 (MCP server, Agent Skills, context engineering, harness design). Each new post must link to the kept cluster posts, never to redirects.

## Daily content agent

Update `source/agent/daily-content-prompt.md` so the agent:
- reads `source/redirects.json` and the current post list, and never drafts a post that duplicates a kept cluster post (it updates that post instead);
- prefers gaps from Phase 11 when choosing a topic.

## Measuring success

- GSC, 4 and 8 weeks after each batch: impressions and average position of kept URLs vs. the cluster's combined baseline; removed URLs moving to "Page with redirect" / "Alternate page with proper canonical tag".
- Indexed blog pages should fall toward ~91 while total blog impressions hold or rise.
- If a kept URL loses more than 30% of the cluster's baseline after 8 weeks, review the merge before continuing.

## Rollback

Each cluster is one PR. `git revert` of that PR restores the markdown, the old HTML, `seo-master.json`, and removes the redirect entries; then rerun the generators.

## Risks

- **Meta refresh is not a true 301.** Google generally treats an instant meta refresh as a permanent redirect, but consolidation can take weeks. Mitigation: canonical tag on the stub, updated internal links, sitemap resubmit.
- **Stale GSC data.** Mitigated by Phase 0.1; the cluster map above will be adjusted to the fresh numbers.
- **Merged posts getting too long.** Merge unique value only; the kept post should be the best answer to one intent, not the sum of all posts.

## Open decisions

1. Landing pages that overlap blog posts: `/fine-tuning-llms/` vs `fine-tuning-llms-guide`, `/ollama-local-llm-guide/` vs `ollama-tutorial`, `/openai-api-tutorial/` vs `openai-api-complete-guide`. Decide per pair after fresh GSC data.
2. Overlapping roadmap landing pages (`/ai-roadmap/`, `/ai-engineering-roadmap/`, `/ai-roadmap-for-developers/`, `/how-to-learn-ai/`, `/llm-roadmap/`) are out of scope here; they need their own consolidation pass.
3. Whether weekly news posts (`this-week-in-ai-*`) stay indexed long term.
