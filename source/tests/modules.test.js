const test   = require('node:test');
const assert = require('node:assert');
const { moduleRefs, sectionLabel, lessonNavHtml } = require('../scripts/lib/modules');
const { renderLesson } = require('../scripts/generate-modules');

const course = {
  headline: 'Become X',
  modules: [
    { n: 1, title: 'One', groups: [{ title: 'A', lessonSlug: 'one' }, { title: 'B <i>' }, { title: 'C', lessonSlug: 'one-c' }] },
    { n: 2, title: 'Two <b>', groups: [{ title: 'D' }] },
    { n: 3, title: 'Three', groups: [{ title: 'E', lessonSlug: 'three' }] },
  ],
};
const template = '{{MODULE_LABEL}}|{{TITLE}}|{{TITLE_SHORT}}|{{DESCRIPTION}}|{{CANONICAL}}|{{DATE}}|{{DATE_DISPLAY}}|{{READ_TIME}}|{{AUTHOR_NAME}}|{{AUTHOR_TITLE}}|{{AUTHOR_INITIALS}}|{{AUTHOR_INITIAL}}|{{AUTHOR_BIO}}|{{AI_NOTE}}|{{UPDATED_META}}|{{NEXT_MODULE}}|{{ARTICLE_SCHEMA}}|{{BREADCRUMB_SCHEMA}}|{{CONTENT}}|{{INLINE_CSS}}';
const meta = { title: 'T', description: 'D', slug: 'one', date: '2026-12-08' };

test('a lesson must be listed in the course data', () => {
  assert.throws(() => moduleRefs(course, 'missing'), /lessonSlug/);
  const ref = moduleRefs(course, 'three');
  assert.strictEqual(ref.moduleIndex, 2);
  assert.strictEqual(sectionLabel(ref), 'Module 3 of 3 \u00b7 Section 1 of 1: E');
});

test('navigation links lessons, marks planned sections and escapes titles', () => {
  const first = lessonNavHtml(course, moduleRefs(course, 'one'), 'p');
  assert.match(first, /Next section:<\/strong> B &lt;i&gt; <span[^>]*>\(lesson planned\)/);
  assert.doesNotMatch(first, /Previous section/);
  const last = lessonNavHtml(course, moduleRefs(course, 'one-c'), 'p');
  assert.match(last, /Previous section:<\/strong> B &lt;i&gt;/);
  assert.match(last, /Next module:<\/strong> <a href="\/paths\/p\/#module-2"[^>]*>Two &lt;b&gt;<\/a>[^]*lesson planned/);
  const end = lessonNavHtml(course, moduleRefs(course, 'three'), 'p');
  assert.match(end, /last module/);
});

test('renderLesson fills every placeholder and keeps code characters in content', () => {
  const html = renderLesson({ template, css: 'a{}', course, pathSlug: 'ai-engineer', meta, body: 'Costs $& and {{context}}' });
  assert.match(html, /^Module 1 of 3 \u00b7 Section 1 of 3: A\|T\|/);
  assert.match(html, /Costs \$&amp; and|Costs \$& and/);
  assert.doesNotMatch(html, /\{\{[A-Z_]+\}\}/);
});

test('renderLesson rejects missing front matter and an unknown lesson', () => {
  assert.throws(() => renderLesson({ template, css: '', course, pathSlug: 'p', meta: { ...meta, date: '' }, body: '' }), /date/);
  assert.throws(() => renderLesson({ template, css: '', course, pathSlug: 'p', meta: { ...meta, slug: 'nope' }, body: '' }), /lessonSlug/);
});

test('only folders in modules/ are treated as paths', () => {
  const { pathDirs } = require('../scripts/generate-modules');
  const fs = require('fs'), os = require('os'), path = require('path');
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mods-'));
  fs.mkdirSync(path.join(root, 'ai-engineer'));
  fs.writeFileSync(path.join(root, '.DS_Store'), '');
  assert.deepStrictEqual(pathDirs(root), ['ai-engineer']);
  assert.deepStrictEqual(pathDirs(path.join(root, 'missing')), []);
});
