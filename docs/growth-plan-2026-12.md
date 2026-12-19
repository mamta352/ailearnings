# Growth Plan, December 2026

Inputs: GSC export 2026-03-04 to 2026-12-05 (170 clicks, 75k impressions, CTR 0.23%), `docs/content-consolidation-plan.md`, and a reference AI Engineer course outline (6 weeks).

## Diagnosis

1. **Ranking, not indexing.** Pages are indexed (impressions grew 2.3x in 60 days) but sit at positions 17 to 45. Page 2+ gets almost no clicks.
2. **Cannibalisation.** 134 posts cover about 91 topics. Several "remove" posts hold real impressions (local-ai-development 916, working-with-local-llms 608, openai-python-client-guide 507, prompt-engineering-guide 488, lora-fine-tuning-explained 483).
3. **Inflated denominator.** About 33% of query impressions are odd long-tail queries ("langchain tutorial for toddlers"). The repo does not contain those words. Ignore them when tracking CTR.
4. **Topic gaps.** The course outline covers a modern agent and harness curriculum. Our site has the older RAG, prompt and API material but almost none of the harness, context, MCP, skills, caching or multi-agent-patterns content.
5. **Geography.** India gives 2/3 of clicks; the US gives 44% of impressions at 0.03% CTR. Content aimed at US queries is not winning there.

## Gap analysis against the reference outline

| Course topic | Status on site |
|---|---|
| LLM basics, tokens, transformers | Exists (how-llms-work, transformer-architecture-explained) |
| How an LLM is trained end to end | Missing (Phase 4 new post) |
| Reasoning models, test-time compute | Missing (Phase 5) |
| Mixture of experts, long context | Missing (Phase 5) |
| LLM token playground project | Missing |
| RAG basics, hybrid search, evals | Exists |
| Query rewriting, metadata filtering and access control, recall@k and MRR | Missing (Phase 1) |
| Reranking | Check; no dedicated post found |
| Workflows vs agents, stop conditions | Missing (Phase 2) |
| Tools, MCP server | Missing (Phase 11) |
| Agent Skills (SKILL.md) | Missing (Phase 11) |
| Tool-calling evals | Missing (Phase 2) |
| Agentic RAG | Missing (Phase 2) |
| Agent = LLM + harness, Claude Code design | Missing (Phase 11) |
| Memory across sessions | Partial (agent-memory) |
| Context engineering (rot, compaction) | Missing (Phase 11) |
| Prompt caching, semantic caching, model routing | Missing (Phase 11) |
| Guardrails, lethal trifecta, sandboxes | Partial (prompt-injection) |
| Harness evals (score, cost, latency) | Missing (Phase 11) |
| Multi-agent patterns, A2A, long-running agents | Partial (multi-agent-systems); rest missing |
| Prompt optimization (DSPy, GEPA) | Missing (Phase 3) |
| CI/CD with eval gates, agent trace grading | Missing (Phase 10) |
| Coding-agent project | Missing |

Most of this is already listed in `CLAUDE.md` phases; none of it is written. The plan below turns it into ordered work.

## Plan

### Step 1: Unblock consolidation (Phase 0 of the consolidation plan)
- `source/redirects.json`, `create-redirect-pages.js`, `check-links.js`, `generate:redirects` in `generate:all`.
- Fix the `how-llms-work` slug collision.
- Confirm sitemap and content-data drop deleted posts.
- Outcome: one PR, no content changes. Gate for everything below.

### Step 2: Consolidate in impression order
Order: RAG (pilot) -> prompt engineering (6.9k impr.) -> open-source LLMs (7.4k) -> fine-tuning -> local LLMs -> the rest.
Adjustments from fresh data:
- Local LLMs: `local-ai-development` and `working-with-local-llms` out-rank the planned keeper in impressions. Check `run-llms-locally` first, then pick the target by data.
- Each keeper must contain the removed post's top queries in title, H1 or an H2 (for example "lora fine tuning explained").
- Add `/rag-tutorial/` (9 clicks) to the RAG cluster decision.
- One cluster per PR, as planned.

### Step 3: Quick CTR fixes (small, no merges)
Rewrite title and description in `seo-master.json` (no contractions), then `seo:apply`:
`rag-evaluation`, `vector-database-comparison`, `gguf-models`, `agent-framework-comparison`, `llm-hardware-guide`, `prompt-engineering-techniques`, `open-source-llms-guide`. Do this together with each cluster merge, not as a separate pass, to avoid double edits.

### Step 4: Fill the gaps (new posts, by search demand)
1. Phase 11 first: MCP server, context engineering, agent = LLM + harness, prompt caching, Agent Skills, prompt injection and the lethal trifecta, agent memory, semantic caching and routing, harness evals.
2. Phase 2 agents: workflows vs agents, agentic RAG, tool-calling evals, multi-agent patterns, long-running agents, A2A.
3. Phase 1 RAG: query rewriting, metadata filtering, retrieval metrics; add a reranking post if missing.
4. Phase 5, 3, 4, 10: reasoning models, MoE and long context, DSPy and GEPA, training end to end, CI/CD eval gates, trace grading.
5. Two projects: Claude Code-style coding agent, LLM token playground.
Every post follows the CLAUDE.md template (hook, code, mistakes, FAQ 5 to 7, takeaways, what to learn next) and links only to kept posts.

### Step 5: Structure for the new curriculum
- Add a "Harness and Context Engineering" path under `paths/` and a 6-week "AI Engineer" path that links existing and new posts in the order of the reference outline (concept names only; no copied text or diagrams).
- Update `source/agent/daily-content-prompt.md`: read `redirects.json` and the post list, prefer Phase 11 gaps, never duplicate a kept post.

### Step 6: Measure
- Weekly: GSC clicks, impressions, position for kept URLs vs cluster baseline. Exclude the odd long-tail queries.
- Success: indexed blog pages toward about 91 plus new ones; average position of keepers improves by 4 weeks; investigate any keeper that loses over 30% of cluster impressions at 8 weeks.
- Request indexing for each merged keeper and new post after deploy.

## Not in scope
Landing page overlap (ai-roadmap variants), weekly news indexing policy, link-building and backlinks (the biggest likely lever for page-2 rankings, but a separate decision).

## Risks
- Redirects via meta refresh consolidate slowly (weeks).
- Writing many new posts while consolidating can dilute focus; keep posts to one intent each.
- Content gaps were inferred from a screenshot outline and a filename grep; confirm each gap before writing.

## Decisions needed
1. Start with Step 1 (tooling) then RAG pilot: yes or reorder?
2. Is a 6-week "AI Engineer" path wanted (Step 5), or only individual posts?
3. Backlinks and promotion: in scope or not?

---

# Addendum: Quality and usefulness plan (AI-generated content)

## Problem
Most posts were generated by AI and published in bulk (many on 2026-03-09 to 2026-03-15). We have no evidence readers find them useful. The only signal so far is GSC: 0.23% CTR, positions 17 to 45, 170 clicks in 9 months. Search engines also down-rank thin, repetitive, unverified AI content, which fits that data. More posts will not fix this; fewer, verified, experience-backed posts will.

## What we can measure today
- GA4 is installed (gtag, one ID). It gives pageviews, engagement time and bounce per page. No custom events yet.
- GSC gives impressions, clicks, position per page and query.
- Not measured: scroll depth, code copy, outbound clicks, reader feedback, whether the code runs.

## Rule changes for all content
1. **Verified code only.** Every code block in a kept or new post must be run once against current library versions; record the versions and run date in a "Tested with" line. If it cannot be run, remove it.
2. **First-hand section.** Each post needs one thing a generic model cannot supply: a real measured result (latency, cost, eval score), a failure you hit, or a decision with reasons. No section means the post is not published.
3. **Human review gate.** A named human reads and approves each post before merge. The daily agent keeps opening draft PRs only; no auto-merge.
4. **Sources.** Claims about models, prices and APIs link to the official doc, with an accessed date.
5. **Honest authorship.** Add an author and an "AI-assisted, reviewed by <name> on <date>" note to posts. Needed for trust, and consistent with search quality guidance on disclosure.
6. **No volume targets.** Drop "10 to 15 new posts" as a goal. Target is posts that pass the gates.

## Phase A: Instrument (1 to 2 days, do first)
Without this we stay blind.
- Add GA4 events to blog templates (`generate-blog.js`) and the landing pages: scroll 50% and 90%, code-block copy, click on "What to Learn Next" links, outbound clicks.
- Add a "Was this helpful? Yes / No" control at the end of each post, sent as a GA4 event (no data stored by us, no PII). Optional free-text on "No" via a link to a form.
- Add Microsoft Clarity or similar session recording only if you accept the privacy and cookie notice impact; otherwise skip it.
- Build a weekly report script (GSC API plus GA4 Data API) writing one table per page: impressions, clicks, CTR, position, avg engagement time, scroll 90%, helpful yes/no.
- Outcome: after 4 weeks we have a usefulness score per page. Until then, no deletions based on "usefulness".

## Phase B: Audit what exists (1 week, can run in parallel with A)
Score every post (134) against a fixed rubric, recorded in a new `source/content-audit.csv`:

| Check | How |
|---|---|
| Code runs | Run each code block in a clean venv with pinned versions; record pass/fail |
| Technically correct | Human skims claims vs official docs; flag outdated APIs (e.g. deprecated LangChain chains, old model names) |
| Distinct intent | Does it overlap another post (use the consolidation plan clusters) |
| First-hand content | Has real numbers or experience: yes/no |
| Search value | GSC impressions and position |

Decision per post: **Keep and upgrade**, **Merge and redirect** (per consolidation plan), or **Remove and redirect to the nearest page** (no value, no traffic, failed rubric). Start with the posts that have traffic: top 25 by impressions. Do the long tail of zero-impression posts in the merge clusters, not one by one.
Cost note: the code-run check is the expensive part; do it for the top 25 first, and spot-check the rest.

## Phase C: Upgrade the top 25 (2 to 3 weeks)
For each post: re-run code, replace weak or wrong sections, add measured results, fix title and description from the query data, add the author and "Tested with" lines, then merge duplicates into it. One PR per post or cluster, reviewed by a human.
Start with: multi-document-rag, gguf-models, prompt-engineering-techniques, open-source-llms-guide, document-chunking-strategies, vector-database-comparison, rag-evaluation, fine-tuning-llms-guide, agent-framework-comparison, llm-hardware-guide.

## Phase D: Consolidation and new posts, now with the gates
Continue the consolidation plan (Phase 0 tooling first). New posts only from the gap list, each passing the six rules above. Aim for about 1 new post per week that has real measurements, not a daily draft. Change the daily agent prompt accordingly: it proposes updates to existing posts and at most one new gap post per week, with test output attached to the PR.

## Phase E: Decide with data (week 6 to 8)
- Posts with impressions but poor engagement or "No" votes: rewrite or merge.
- Posts with good engagement but low CTR: fix the title and description.
- Posts with no impressions, no engagement and no unique value after 90 days: remove and redirect.
- Compare against the baseline: avg position and clicks of the top 25 at 4 and 8 weeks.

## Timeline
| Week | Work |
|---|---|
| 1 | Phase A instrumentation; Phase 0 redirect tooling; start audit of top 25 |
| 2 to 4 | Phase C upgrades of the top 25 plus the RAG pilot cluster |
| 4 | First usefulness data; first GSC comparison |
| 5 to 8 | Prompt engineering, open-source LLM, fine-tuning clusters; first 3 to 4 gap posts |
| 8 | Phase E review; decide whether to keep expanding or hold |

## What this plan cannot promise
- Rankings. Positions 17 to 45 can improve with better content, but backlinks and domain trust matter and are not covered here.
- Reader usefulness data takes about 4 weeks of traffic; at about 10 clicks a day for the busiest pages the sample is small. Treat early numbers as directional.

## Decisions needed
1. Are you willing to add the author and "AI-assisted, reviewed" disclosure on posts?
2. Who is the named human reviewer, and how many hours a week is realistic? This sets the pace; 1 reviewed post per week is a safe default.
3. OK to add the helpful-vote control and GA4 events (Phase A)? Session recording is optional.
4. Reduce the daily agent to draft-PR updates plus one new post per week?

---

# Addendum: Platform direction and design (decided 2026-12-08)

## Decisions recorded
- The site moves from a list of resources to a teaching platform. Free external resources stay as "Go deeper" references inside each module.
- Content stays free. No content selling.
- **No ads.** Monetise through reach: email list, disclosed affiliate links, later sponsorships.
- Site design is delegated to Claude; the developer approves.

## Information architecture
- **Path** (5 existing: ai-engineer, llm-engineer, ai-product-engineer, ml-engineer, ai-research-engineer). Start with `ai-engineer`.
- **Module** = one lesson inside a path, in order. Lives at `/paths/<path>/<module>/`.
- **Blog posts** become reference articles; each is linked from the module that needs it. A post that no module uses is a candidate for merge or removal.
- **Projects** become module capstones.

## Module template (every module has the same shape)
1. Outcome: what you can do after this module (one sentence).
2. Prerequisites: links to earlier modules.
3. Lesson: concept from first principles, then a worked example.
4. Code: runnable, tested, with a "Tested with" line.
5. Exercise plus a self-check (short quiz or "your output should look like this").
6. Common mistakes.
7. Go deeper: 3 to 6 external free resources, each with a one-line reason and a checked date.
8. Next module button, "Was this helpful?" vote, email capture.

## Design principles
- Reading-first, fast, static. Keep the existing static generation; no heavy framework change.
- Path overview page shows the ordered modules. Any "mark as done" is kept in the learner's own browser only; we never see it, so we make no claim about tracking progress. Accounts only if later justified and stated plainly.
- Left sidebar with the module list, "on this page" table of contents, mobile-friendly, accessible (contrast, keyboard, headings).
- No ads, no pop-ups. One email capture block per module, placed after the lesson.
- Affiliate links only inside "Go deeper" or tools sections, marked as affiliate.
- Each module and path page has a clear title and description for search; paths are the primary entry pages for search.

## Build sequence
1. Define the module format in markdown frontmatter (`path`, `order`, `outcome`, `prereqs`, `resources[]`) and a generator, `generate-modules.js`, following the existing blog and paths generators.
2. Build the path overview page, module page layout, progress and sidebar.
3. Pilot: `ai-engineer` path, 6 modules matching the reference outline (intro, LLM fundamentals, RAG and retrieval, agents and tools, harness engineering, multi-agent systems). Each module absorbs and links the existing kept posts, and gets new content from the gap list.
4. Add the events from Phase A: module start, scroll, exercise completion, helpful vote, email signup, affiliate click.
5. Review pilot data at 4 weeks, then extend to the other paths.

## Impact on earlier plans
- Consolidation clusters are done in service of modules: the keeper post for a cluster is the reference for one module.
- New posts are written as module lessons first, so the gap list is ordered by path order, not by search demand.
- Monetisation: email capture comes first, with affiliate links and sponsorships later.
