#!/usr/bin/env bash
# Drafts one AI blog post with Claude Code and opens a draft PR for human review.
# Never touches main. Usage: daily-content-agent.sh [--dry-run]   (dry run: no push, no PR)
# Env: AGENT_BASE_REF (default origin/main), AGENT_MODEL (default opus), AGENT_MAX_BUDGET_USD (default 3)
set -euo pipefail

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TODAY="$(date +%F)"
WEEKDAY="$(LC_ALL=C date +%A)"
BRANCH="content/daily-${TODAY}"
BASE_REF="${AGENT_BASE_REF:-origin/main}"
MODEL="${AGENT_MODEL:-opus}"
BUDGET_USD="${AGENT_MAX_BUDGET_USD:-3}"
STATE_DIR="${HOME}/.cache/ailearnings-agent"
WT="${STATE_DIR}/worktree"
LOCK="${STATE_DIR}/lock"
RUN_DIR="${HOME}/Library/Logs/ailearnings-agent/${TODAY}"
STATUS_FILE="${RUN_DIR}/status.txt"
PR_BODY_FILE="${RUN_DIR}/pr-body.md"
LOG="${RUN_DIR}/run.log"

mkdir -p "$STATE_DIR" "$RUN_DIR"
exec >>"$LOG" 2>&1
log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

notify() {
  osascript -e "display notification \"$1\" with title \"ailearnings daily agent\"" >/dev/null 2>&1 || true
}

fail() {
  log "FAIL: $*"
  notify "Failed: $* (see $LOG)"
  exit 1
}

if [[ -d "$LOCK" ]] && [[ -n "$(find "$LOCK" -maxdepth 0 -mmin +180)" ]]; then
  log "removing stale lock $LOCK"
  rmdir "$LOCK"
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  log "another run holds $LOCK; exiting"
  exit 0
fi

DELETE_LOCAL_BRANCH=0
cleanup() {
  local code=$?
  if [[ -d "$WT" ]]; then
    git -C "$REPO" worktree remove --force "$WT" >/dev/null 2>&1 || log "warn: could not remove worktree $WT"
  fi
  if [[ "$DELETE_LOCAL_BRANCH" == "1" ]]; then
    git -C "$REPO" branch -D "$BRANCH" >/dev/null 2>&1 || log "warn: could not delete local $BRANCH"
  fi
  rmdir "$LOCK" 2>/dev/null || true
  log "exit $code"
}
trap cleanup EXIT

for bin in git node npm claude gh; do
  command -v "$bin" >/dev/null || fail "$bin not found on PATH ($PATH)"
done

log "start: branch=$BRANCH base=$BASE_REF model=$MODEL budget=\$$BUDGET_USD dry_run=$DRY_RUN"

git -C "$REPO" fetch --quiet origin main || fail "git fetch failed"
if git -C "$REPO" ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  log "$BRANCH already exists on origin; nothing to do"
  exit 0
fi

git -C "$REPO" worktree prune
[[ -e "$WT" ]] && rm -rf "$WT"
git -C "$REPO" rev-parse --verify --quiet "${BASE_REF}^{commit}" >/dev/null || fail "base ref $BASE_REF not found"
git -C "$REPO" worktree add --quiet -B "$BRANCH" "$WT" "$BASE_REF" || fail "worktree add failed"
[[ -f "$WT/source/agent/daily-content-prompt.md" ]] || fail "$BASE_REF has no source/agent/daily-content-prompt.md (merge feature/daily-content-agent first, or set AGENT_BASE_REF)"
ln -s "$REPO/source/node_modules" "$WT/source/node_modules"
rm -f "$STATUS_FILE" "$PR_BODY_FILE"

PROMPT="$(cat "$WT/source/agent/daily-content-prompt.md")

TODAY=${TODAY}
WEEKDAY=${WEEKDAY}
STATUS_FILE=${STATUS_FILE}
PR_BODY_FILE=${PR_BODY_FILE}"

log "running claude"
(
  cd "$WT/source"
  claude -p "$PROMPT" \
    --model "$MODEL" \
    --max-budget-usd "$BUDGET_USD" \
    --permission-mode dontAsk \
    --allowedTools Read Write Edit Glob Grep WebFetch WebSearch \
    --disallowedTools Bash \
    --strict-mcp-config \
    --add-dir "$RUN_DIR" \
    --output-format json > "${RUN_DIR}/claude-result.json"
) || fail "claude exited non-zero"

[[ -s "$STATUS_FILE" ]] || fail "agent wrote no status file"
STATUS="$(head -n1 "$STATUS_FILE")"
log "agent status: $STATUS"

if [[ "$STATUS" == SKIP:* ]]; then
  DELETE_LOCAL_BRANCH=1
  exit 0
fi
MAX_POSTS=1
[[ "$WEEKDAY" == "Friday" ]] && MAX_POSTS=2
SLUGS=()
while IFS= read -r line; do
  [[ -z "$line" ]] && continue
  [[ "$line" =~ ^POST:\ ([a-z0-9-]+)$ ]] || fail "unexpected status line: $line"
  SLUGS+=("${BASH_REMATCH[1]}")
done < "$STATUS_FILE"
[[ "${#SLUGS[@]}" -ge 1 && "${#SLUGS[@]}" -le "$MAX_POSTS" ]] || fail "expected 1 to ${MAX_POSTS} posts, status lists ${#SLUGS[@]}"
[[ "$(printf '%s\n' "${SLUGS[@]}" | sort -u | wc -l | tr -d ' ')" == "${#SLUGS[@]}" ]] || fail "duplicate slug in status"
SLUG_LIST="${SLUGS[*]}"
[[ -s "$PR_BODY_FILE" ]] || fail "agent wrote no PR body"

cd "$WT"

assert_paths() {
  local allowed="$1" bad
  bad="$(git status --porcelain --untracked-files=all | cut -c4- | grep -vE "$allowed" || true)"
  [[ -z "$bad" ]] || fail "agent changed files outside the allow-list: $(echo "$bad" | tr '\n' ' ')"
}

assert_paths '^source/blog/posts/[a-z0-9-]+\.md$|^source/seo-master\.json$|^source/node_modules$'

NEW_POSTS="$(git status --porcelain --untracked-files=all -- source/blog/posts | grep -c '^??' || true)"
EDITED_POSTS="$(git status --porcelain -- source/blog/posts | grep -c '^ M' || true)"
[[ "$NEW_POSTS" == "${#SLUGS[@]}" ]] || fail "expected ${#SLUGS[@]} new post(s), found $NEW_POSTS"
[[ "$EDITED_POSTS" -le 1 ]] || fail "agent edited $EDITED_POSTS existing posts (max 1)"

for SLUG in "${SLUGS[@]}"; do
POST="source/blog/posts/${SLUG}.md"
[[ -f "$POST" ]] || fail "status names $POST but it does not exist"

node - "$POST" "$SLUG" <<'NODE' || fail "frontmatter or seo-master validation failed"
const fs = require('fs');
const [file, slug] = process.argv.slice(2);
const fm = fs.readFileSync(file, 'utf8').match(/^---\n([\s\S]*?)\n---\n/);
if (!fm) throw new Error('no frontmatter');
const field = k => (fm[1].match(new RegExp(`^${k}:\\s*"(.*)"\\s*$`, 'm')) || [])[1];
const title = field('title'), desc = field('description');
if (field('slug') !== slug) throw new Error('slug mismatch');
if (!title || title.length > 60) throw new Error(`title missing or > 60 chars: ${title}`);
if (!desc || desc.length > 160) throw new Error(`description missing or > 160 chars`);
if (/['’]/.test(title + desc)) throw new Error('apostrophe in title/description');
if (!/^sources:\s*\[.*https:\/\//m.test(fm[1])) throw new Error('no sources listed');
const seo = JSON.parse(fs.readFileSync('source/seo-master.json', 'utf8'));
const hits = seo.pages.filter(p => p.url === `https://ailearnings.in/blog/${slug}/`);
if (hits.length !== 1) throw new Error(`seo-master has ${hits.length} entries for ${slug}`);
NODE
done

log "regenerating site"
(
  cd source
  npm run -s generate:content-data
  npm run -s generate:blog
  npm run -s generate:sitemap
) || fail "site generation failed"

assert_paths '^source/blog/posts/[a-z0-9-]+\.md$|^source/seo-master\.json$|^source/src/content-data\.js$|^blog/|^sitemap[a-z-]*\.xml$|^source/node_modules$'
for SLUG in "${SLUGS[@]}"; do
  [[ -f "blog/${SLUG}/index.html" ]] || fail "blog/${SLUG}/index.html was not generated"
done

git status --porcelain --untracked-files=all | cut -c4- | grep -v '^source/node_modules$' | tr '\n' '\0' | xargs -0 git add --
git commit --quiet -m "Daily content: ${SLUG_LIST// /, }" || fail "commit failed"
log "committed $(git rev-parse --short HEAD)"

if [[ "$DRY_RUN" == "1" ]]; then
  log "dry run: not pushing. Inspect with: git -C $REPO log -1 -p $BRANCH"
  notify "Dry run drafted ${SLUG_LIST} on local branch ${BRANCH}"
  exit 0
fi

git push --quiet -u origin "$BRANCH" || fail "push failed"
PR_URL="$(gh pr create --draft --base main --head "$BRANCH" \
  --title "Daily content: ${SLUG_LIST// /, }" --body-file "$PR_BODY_FILE")" || fail "gh pr create failed"
DELETE_LOCAL_BRANCH=1
log "opened $PR_URL"
notify "Draft PR ready: ${SLUG_LIST}"
