const test   = require('node:test');
const assert = require('node:assert');
const { checkPost, checkExternalLinks } = require('../scripts/lib/post-checks');
const { extractCodeBlocks, splitFrontmatter } = require('../scripts/lib/post');

const good = (over = {}) => `---
title: "${over.title || 'Build a RAG App (2026)'}"
description: "${over.description || 'Learn to build a retrieval app with tested code.'}"
slug: "${over.slug || 'sample'}"
date: "2026-12-08"
keywords: ["rag"]
---

# Sample

Intro.

${over.python === false ? '' : '**Tested with:** python 3.13, run on 2026-12-08.\n\n```python\nprint(1)\n```\n'}

## Frequently Asked Questions

**One?**
a

**Two?**
a

**Three?**
a

**Four?**
a

**Five?**
a

## Key Takeaways

- x

## What to Learn Next

- y
${over.extra || ''}`;

const run = (raw, file = 'blog/posts/sample.md') => checkPost({ file, raw });

test('a well-formed post has no errors or warnings', () => {
  const r = run(good());
  assert.deepStrictEqual(r.errors, []);
  assert.deepStrictEqual(r.warnings, []);
});

test('title over 60 characters, description over 155 and apostrophes are errors', () => {
  const r = run(good({ title: 'x'.repeat(61), description: "It's " + 'y'.repeat(160) }));
  const rules = r.errors.map(e => e.rule);
  assert.ok(rules.includes('title'));
  assert.ok(rules.includes('description'));
  assert.ok(rules.includes('description-apostrophe'));
});

test('slug that differs from the file name is an error', () => {
  assert.ok(run(good({ slug: 'other' })).errors.some(e => e.rule === 'slug'));
});

test('missing frontmatter and an unclosed code fence are errors', () => {
  assert.ok(run('# no frontmatter').errors.some(e => e.rule === 'frontmatter'));
  assert.ok(run(good({ extra: '\n```python\nprint(2)\n' })).errors.some(e => e.rule === 'code-fence'));
});

test('python blocks without a Tested with line warn', () => {
  const raw = good({ python: false, extra: '\n```python\nprint(3)\n```\n' });
  assert.ok(run(raw).warnings.some(w => w.rule === 'tested-with'));
});

test('filler phrases warn with the right line number, even after a code block', () => {
  const raw = good({ extra: '\nWe leverage the framework.\n' });
  const w = run(raw).warnings.find(x => x.rule === 'style');
  assert.ok(w);
  assert.strictEqual(raw.split('\n')[w.line - 1].includes('leverage'), true);
});

test('wrong FAQ count and missing sections warn', () => {
  const raw = good().replace(/\*\*Five\?\*\*\na\n\n/, '').replace('## Key Takeaways', '## Summary');
  const rules = run(raw).warnings.map(w => w.rule);
  assert.ok(rules.includes('faq'));
  assert.ok(rules.includes('section'));
});

test('extractCodeBlocks honours the no-run marker only directly above a fence', () => {
  const body = '<!-- no-run: needs a key -->\n```python\na=1\n```\n\ntext\n<!-- no-run: stale -->\ntext\n```python\nb=2\n```\n';
  const { blocks } = extractCodeBlocks(body);
  assert.strictEqual(blocks[0].skip, 'needs a key');
  assert.strictEqual(blocks[1].skip, null);
  assert.strictEqual(splitFrontmatter('---\na: b\n---\nbody').fm, 'a: b');
});

test('external link check reports non-2xx and network errors', async () => {
  const fake = async url => {
    if (url.includes('bad')) return { status: 404, ok: false };
    if (url.includes('boom')) throw Object.assign(new Error('x'), { name: 'TimeoutError' });
    return { status: 200, ok: true };
  };
  const r = await checkExternalLinks('[a](https://ok.example/) [b](https://bad.example/) [c](https://boom.example/)', { fetchImpl: fake });
  assert.deepStrictEqual(r.map(x => x.ok), [true, false, false]);
  assert.strictEqual(r[2].error, 'TimeoutError');
});
