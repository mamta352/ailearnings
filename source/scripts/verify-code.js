#!/usr/bin/env node
/**
 * verify-code.js
 * Publishing gates G5 and G6: runs every Python block of a post in order, in one
 * namespace, and writes source/evidence/<slug>.json (versions, what ran, what did not).
 *
 * Blocks that cannot run (need a paid key, a GPU, a service) are marked in the post
 * with the line  <!-- no-run: reason -->  directly above the fence.
 * Posts that call external services can have a stub file, source/evidence/stubs/<slug>.py,
 * that runs first and replaces them with fakes. A stub may call prelude("other-slug", n)
 * to run the first n blocks of another post.
 *
 * Usage: node scripts/verify-code.js <slug> [--python /path/to/venv/bin/python] [--no-write]
 * The interpreter comes from --python, $VERIFY_PYTHON, or python3.
 */
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { splitFrontmatter, extractCodeBlocks } = require('./lib/post');

const SOURCE = path.resolve(__dirname, '..');
const EVIDENCE = path.join(SOURCE, 'evidence');
const POST_DIRS = ['blog/posts', 'blog/roadmap-guides', 'projects/posts', 'modules/ai-engineer'];

function findPost(slug) {
  for (const d of POST_DIRS) {
    const f = path.join(SOURCE, d, `${slug}.md`);
    if (fs.existsSync(f)) return f;
  }
  return null;
}

function pythonBlocks(file) {
  const { body, bodyOffset } = splitFrontmatter(fs.readFileSync(file, 'utf8'));
  const { blocks, unclosed } = extractCodeBlocks(body, bodyOffset);
  if (unclosed) throw new Error(`${file}: unclosed code fence at line ${unclosed}`);
  return blocks
    .filter(b => ['python', 'py'].includes(b.lang))
    .filter(b => !/^\s*(pip|export)\s/.test(b.code))
    .map(b => ({ line: b.line, code: b.code, skip: b.skip }));
}

const RUNNER_ENV_KEYS = ['PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR'];

function runnerEnv(env = process.env) {
  return Object.fromEntries(RUNNER_ENV_KEYS.filter(k => env[k] !== undefined).map(k => [k, env[k]]));
}

function verify(slug, { python, write = true } = {}) {
  const file = findPost(slug);
  if (!file) throw new Error(`No post with slug "${slug}"`);
  const blocks = pythonBlocks(file);
  if (!blocks.length) return { slug, blocks: 0, failed: 0, evidence: null };

  const stubFile = path.join(EVIDENCE, 'stubs', `${slug}.py`);
  const stubText = fs.existsSync(stubFile) ? fs.readFileSync(stubFile, 'utf8') : '';
  const posts = { [slug]: blocks };
  for (const m of stubText.matchAll(/prelude\(\s*["']([a-z0-9-]+)["']/g)) {
    const other = findPost(m[1]);
    if (other) posts[m[1]] = pythonBlocks(other);
  }

  const run = spawnSync(python, [path.join(__dirname, 'lib', 'verify_runner.py')], {
    input: JSON.stringify({ slug, blocks, stub: stubText ? stubFile : null, posts }),
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
    timeout: 10 * 60 * 1000,
    env: runnerEnv(),
  });
  if (run.error) throw new Error(`Could not run ${python}: ${run.error.message}`);
  const lastLine = (run.stdout || '').trim().split('\n').pop();
  let out;
  try { out = JSON.parse(lastLine); } catch { throw new Error(`Runner failed:\n${run.stderr || run.stdout}`); }
  if (out.fatal) throw new Error(out.fatal);

  const count = s => out.results.filter(r => r.status === s).length;
  const evidence = {
    slug,
    verified_on: new Date().toISOString().slice(0, 10),
    runtime: `python ${out.python}`,
    packages: out.packages,
    stub: stubText ? `evidence/stubs/${slug}.py` : null,
    code_blocks: { total: blocks.length, executed: count('executed'), skipped: count('skipped'), failed: count('failed') },
    failures: out.results.filter(r => r.status === 'failed'),
    skipped: out.results.filter(r => r.status === 'skipped'),
  };
  if (write) {
    fs.mkdirSync(EVIDENCE, { recursive: true });
    fs.writeFileSync(path.join(EVIDENCE, `${slug}.json`), JSON.stringify(evidence, null, 2) + '\n');
  }
  return { slug, blocks: blocks.length, failed: evidence.code_blocks.failed, evidence };
}

module.exports = { verify, pythonBlocks, runnerEnv };

if (require.main === module) {
  const args = process.argv.slice(2);
  const slug = args.find(a => !a.startsWith('--') && args[args.indexOf(a) - 1] !== '--python');
  const pi = args.indexOf('--python');
  const python = (pi !== -1 && args[pi + 1]) || process.env.VERIFY_PYTHON || 'python3';
  if (!slug) { console.error('Usage: node scripts/verify-code.js <slug> [--python PATH] [--no-write]'); process.exit(2); }
  try {
    const r = verify(slug, { python, write: !args.includes('--no-write') });
    if (!r.evidence) { console.log(`${slug}: no Python blocks`); process.exit(0); }
    const e = r.evidence;
    console.log(`${slug}: ${e.code_blocks.executed}/${e.code_blocks.total} executed, ${e.code_blocks.skipped} skipped, ${e.code_blocks.failed} failed (${e.runtime})`);
    for (const f of e.failures) console.log(`  FAIL line ${f.line}: ${f.error}`);
    for (const s of e.skipped) console.log(`  skipped line ${s.line}: ${s.reason}`);
    process.exit(e.code_blocks.failed ? 1 : 0);
  } catch (err) { console.error(err.message); process.exit(2); }
}
