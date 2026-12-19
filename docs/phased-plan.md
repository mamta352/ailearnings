# Phased Plan: from AI-generated pile to a trusted learning platform

Date: 2026-12-08. Supersedes the ordering in `growth-plan-2026-12.md`; details live in `content-guide.md` and `content-consolidation-plan.md`.

## Where we start (measured)

| Fact | Number | Source |
|---|---|---|
| Search clicks, last 12 months | 170 from 75k impressions (0.23% CTR) | GSC export 2026-12-08 |
| Average position of pages with traffic | 17 to 45 | GSC |
| Share of clicks from India | 65% (110 of 170) | GSC |
| Users, this year | 1.6K active, 3.9K views, 0 key events | GA4 screenshot |
| Posts | 134 covering about 91 topics | consolidation plan |
| Best RAG post, code on current LangChain | 3 broken imports, 1 double-search bug, 1 filter that matched nothing | found 2026-12-08 |
| Modern topics with no post | harness, context engineering, MCP, skills, caching, multi-agent patterns | gap analysis |

## What success means

Reached in 6 months, measured the same way as the baseline above:

| Goal | Target | How measured |
|---|---|---|
| Search reach | 10x clicks per month vs the last 90 days; keeper pages mostly at positions 1 to 10 for their target query | GSC |
| Usefulness | Modules show average engagement time and helpful votes; at least 60% "yes" on posts with 30+ votes | GA4 events and vote control |
| Trust | 100% of code blocks in kept posts executed or marked not run; every post reviewed and dated | `verify:code`, evidence files |
| Focus | One URL per intent: indexed blog pages fall from 134 toward about 91 while impressions hold or rise | GSC coverage, sitemap |
| Audience owned | Email list growing weekly, only if a signup provider is chosen and the page says what is stored | provider count |

Targets other than the first are proposals; re-set them after Phase 3 data.

## Principles that apply to every phase

1. **Fewer, better pages.** Merge before writing. Every removed URL redirects.
2. **Run it or say you did not.** Code is executed in a pinned environment; the post states what ran.
3. **Written like a person, for a person.** AI-assisted, human-edited, no invented anecdotes (content guide section 4).
4. **A human approves every post** in a pull request. Rollback is `git revert`.
5. **Decide from data, after enough of it.** Do not judge usefulness before four weeks of events.
6. **Promise only what we can do.** We store nothing about visitors, so no page claims personal progress, history, certificates or reminders. Anything we say about tracking is checked against what the code does.
7. **No ads.** Reach is monetised through email, disclosed affiliate links and later sponsorships.

## Phase 0: Foundations (week 1) – done

| Deliverable | Status |
|---|---|
| Redirect stubs, `redirects.json`, `generate:redirects` | Done, tested |
| `check:links` (fails on missing or redirected internal links) | Done, tested |
| Unit tests for the tooling (`npm test`) | Done, 33 passing (2026-12-19) |
| Sitemap skips redirect stubs | Done |
| Growth plan, consolidation plan, content guide | Written |

Exit criterion: a post can be removed, redirected and the site rebuilt with no broken internal links. **Met.**

## Phase 1: RAG pilot (weeks 1 to 2) – done, awaiting review

Goal: prove the merge workflow on one cluster before repeating it.

| Step | Status |
|---|---|
| `build-rag-app` rewritten, code run with fake models, imports fixed | Done |
| 4 duplicates removed and redirected to `build-rag-app`, 16 links repointed | Done |
| `rag-architecture-guide` updated (query transformation, rerank, filter, order, tested wiring) | Done; both sources removed and redirected |
| `production-rag` updated (imports, token budget, anti-patterns, softened unsourced numbers) | Done; source removed and redirected |
| `document-chunking-strategies` updated from `rag-chunking-strategies` | Done; source removed and redirected |
| Delete the 4 remaining sources, add redirects, repoint links, regenerate, check links | Done; `check:links` and `npm test` pass, removed URLs absent from listing and sitemaps, 4 keepers have a "Tested with" line |
| Mamta reviews the pull request | Open |

Exit criteria:
- All 9 duplicate URLs redirect to their keepers; `check:links` and `npm test` pass.
- Removed URLs are absent from the blog listing and sitemaps.
- Each keeper has a "Tested with" line that says what was run.
- Mamta reviews the pull request. (Reviewer list to be provided; Mamta for now.)

Pilot learnings go into `content-guide.md` before Phase 2.

## Phase 2: Quality tooling and measurement (weeks 2 to 3) – in progress

Status 2026-12-19: `check:post` and `verify:code` exist with tests; `check:post` reports 56 errors (52 titles too long, 3 apostrophes, 1 description) and 290 warnings across 153 files. CI (`build.yml`) runs only `npm run build`. GA4 events, vote, email capture, weekly report and the daily agent change are not started.

| Deliverable | Why |
|---|---|
| `check:post`: frontmatter, title and description limits, no apostrophes in those fields, required sections, FAQ count, external links return 200, banned-phrase and heading-pattern scan | Gates G1 to G4 as code |
| `verify:code`: extract Python and shell blocks, run in a pinned virtual environment with fake or recorded services, write the "Tested with" data and `source/evidence/<slug>.json` | Gates G5 and G6; it would have caught today's broken imports |
| GA4 events: scroll 50% and 90%, code copy, "What to learn next" click, outbound click | Behaviour data |
| "Was this helpful?" vote and email capture on posts | Usefulness and owned audience |
| Weekly report script joining GSC and GA4 per page | One table to decide from |
| Daily agent changed: updates and one new post per week, evidence file and check output attached to the PR | Stops volume without verification |

Exit criteria: the tooling runs in CI on every content PR; a deliberately broken import or an apostrophe in a title fails the check; the first weekly report is produced.

## Phase 3: Consolidate the rest (weeks 3 to 6)

One cluster per PR, in this order, adjusted to fresh GSC data: prompt engineering (6.9k impressions), open-source LLMs (7.4k), fine-tuning, local LLMs (check `local-ai-development` and `working-with-local-llms` first, they out-rank their planned keeper), APIs, agents, vector databases, roadmaps and ML fundamentals.
For each: read all posts, rewrite the keeper to the content guide, run the code, put top removed-post queries in the keeper, repoint links, redirect, regenerate, check.

Exit criteria: about 91 posts remain; zero broken internal links; each keeper verified and reviewed. Baseline GSC numbers are recorded per cluster before the merge so the 4- and 8-week comparison is possible.

## Phase 4: Upgrade the top pages (weeks 4 to 8, overlaps Phase 3)

Top 25 pages by impressions that are not part of a cluster merge: run the code, add one measured or first-hand element, fix the title and description from the real query data, add the byline and reviewed date.
Start with `multi-document-rag`, `gguf-models`, `rag-evaluation`, `vector-database-comparison`, `agent-framework-comparison`, `llm-hardware-guide`, `fine-tuning-llms-guide`.

Exit criteria: all 25 verified and reviewed; CTR for pages at positions 1 to 15 re-measured at 4 weeks.

## Phase 5: Build the platform (weeks 6 to 12) – started early

Status 2026-12-19: `generate-modules.js` and the AI Engineer path overview are built, with 13 lessons in `source/modules/ai-engineer/` (setup to agent evals) and evidence files. Module 5 (harness engineering) and module 6 (multi-agent) have no lessons yet. `rag-answering`, `rag-ingestion` and `rag-retrieval` have 3 FAQ questions instead of 5 to 7.

1. Module format (`path`, `order`, `outcome`, `prereqs`, `resources[]`) and `generate-modules.js`.
2. Path overview page, module layout, sidebar. Optional "mark as done" checkboxes kept in the learner's own browser (localStorage). We cannot see them, they do not follow the learner to another device, and no page may promise progress tracking beyond that.
3. Pilot path: **AI Engineer**, six modules (start here, LLM fundamentals, RAG, agents and tools, harness engineering, multi-agent), each using the module template, existing keepers as reference, and "Go deeper" links with a reason and a checked date.
4. New lessons written in this order: harness engineering, agents and tools, RAG additions (query rewriting, metadata filtering, retrieval metrics, reranking), LLM fundamentals, multi-agent. About one verified lesson per week.
5. Projects as capstones: coding agent with project memory; LLM token playground.

Exit criteria: module 5 and module 4 live end to end with tested code and exercises; learners can follow the path in order; anonymous GA4 events show how many sessions reached each module and exercise. We know aggregate counts, not who a learner is or where they are on the path.

## Phase 6: Grow reach and measure (week 12 onward)

| Action | Measure |
|---|---|
| Submit new and merged URLs for indexing; weekly digest on Fridays | Indexed pages, impressions |
| Email: weekly lesson summary to the list | Signups, opens |
| Share lessons where developers already are (communities, forums) with something useful, not links | Referral traffic |
| Add disclosed affiliate links in "Go deeper" only | Affiliate clicks |
| Contact developer-tool companies for sponsorship once there are a few thousand monthly visits | Inquiries |
| Review at weeks 4 and 8 after each batch: keep, rewrite or remove | Section "Decision rules" below |

## Decision rules (so opinions do not decide)

- Merge result loses more than 30% of the cluster baseline impressions after 8 weeks: review the merge before the next cluster.
- Page has impressions but CTR under 0.5% at position 15 or better: rewrite title and description.
- Page has good engagement time but few impressions: link to it from modules and refresh its title.
- Page has no impressions, no engagement and no unique value after 90 days: remove and redirect.
- Post fails `verify:code` or gets "no" votes above 40% with 30+ votes: rewrite or merge, not leave.

## Risks and how we handle them

| Risk | Mitigation |
|---|---|
| Content still reads as generic AI | Voice rules in the guide, human edit, banned-phrase scan, real first-hand element required, no invented anecdotes |
| Merged posts lose rankings | Baselines recorded, redirects plus canonicals, internal links updated, 8-week review |
| Code in posts is wrong | Executed in a pinned environment; post states what ran and what did not |
| Reviewer becomes the bottleneck | One post or cluster per PR; weekly rhythm; start with one verified lesson a week |
| Traffic stays low despite quality | Phase 6 promotion, email list as an owned channel, accept that backlinks are the part we cannot automate |
| Sitemap and listing regeneration touches many files | Run generators deliberately; review the diff before committing |

## Decisions still open

1. Reviewer list (Mamta for now). Hours per week.
2. Named author on every post is decided. Still open: whether to add the one-line "drafted with AI assistance, reviewed by <name>" note (recommended, not required).
3. Confirm the target numbers above after Phase 3 data.
