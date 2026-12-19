#!/usr/bin/env node
/**
 * check-post.js
 * Publishing gates G1 to G4 as code: frontmatter, title and description rules,
 * required sections, tested-with line, style scan, optional external links.
 *
 * Usage:
 *   node scripts/check-post.js                 all posts (errors fail, warnings print)
 *   node scripts/check-post.js slug-a slug-b   only these posts
 *   node scripts/check-post.js --changed       posts changed vs git HEAD
 *   node scripts/check-post.js --external      also check external links return 2xx
 *   node scripts/check-post.js --strict        warnings fail too
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { checkPost, checkExternalLinks } = require('./lib/post-checks');

const SOURCE = path.resolve(__dirname, '..');
const DIRS = [['blog/posts', 'post'], ['blog/roadmap-guides', 'post'], ['projects/posts', 'project'], ['modules/ai-engineer', 'post']];
const args = process.argv.slice(2);
const flags = new Set(args.filter(a => a.startsWith('--')));
const slugs = args.filter(a => !a.startsWith('--'));

function allFiles() {
  return DIRS.flatMap(([dir, type]) => {
    const abs = path.join(SOURCE, dir);
    return fs.existsSync(abs) ? fs.readdirSync(abs).filter(f => f.endsWith('.md')).map(f => ({ file: path.join(dir, f), type })) : [];
  });
}

function changedFiles() {
  const out = execFileSync('git', ['status', '--porcelain', '-z', '--untracked-files=all', '--', 'blog', 'projects', 'modules'], { cwd: SOURCE, encoding: 'utf8' });
  const entries = out.split('\0').filter(Boolean);
  const changed = new Set();
  for (let i = 0; i < entries.length; i++) {
    changed.add(entries[i].slice(3).replace(/^source\//, ''));
    if (/^[RC]/.test(entries[i])) i++;
  }
  return changed;
}

(async () => {
  let files = allFiles();
  if (slugs.length) files = files.filter(f => slugs.includes(path.basename(f.file, '.md')));
  if (flags.has('--changed')) { const c = changedFiles(); files = files.filter(f => c.has(f.file)); }
  if (!files.length) { console.log('No posts to check.'); return; }

  let errorCount = 0, warnCount = 0;
  for (const { file, type } of files) {
    const raw = fs.readFileSync(path.join(SOURCE, file), 'utf8');
    const r = checkPost({ file, raw, type });
    const lines = [...r.errors.map(e => ['error', e]), ...r.warnings.map(w => ['warn ', w])];
    if (flags.has('--external')) {
      for (const l of await checkExternalLinks(raw)) if (!l.ok) lines.push(['error', { rule: 'external-link', msg: `${l.url} returned ${l.status || l.error}` }]);
    }
    if (lines.length) {
      console.log(file);
      for (const [level, x] of lines) console.log(`  ${level} [${x.rule}]${x.line ? ` line ${x.line}` : ''}: ${x.msg}`);
    }
    errorCount += lines.filter(([l]) => l === 'error').length;
    warnCount += lines.filter(([l]) => l === 'warn ').length;
  }
  console.log(`\n${files.length} post(s) checked: ${errorCount} error(s), ${warnCount} warning(s)`);
  if (errorCount || (flags.has('--strict') && warnCount)) process.exit(1);
})().catch(e => { console.error(e); process.exit(2); });
