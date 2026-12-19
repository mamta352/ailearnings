const test   = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { renderCourse, validate } = require('../scripts/lib/course');

const base = () => ({
  headline: 'H', lead: 'L', prerequisites: 'P', glance: [['Cost', 'Free']], outcomes: ['O'],
  modules: [{ n: 1, title: 'T <b>', outcome: 'do x', groups: [{ title: 'G <i>', items: [{ t: 'tokens' }, { t: 'later', planned: true }] }], flow: ['A', 'B'], read: [{ title: 'RAG', url: '/blog/build-rag-app/' }, { title: 'Other', url: '/blog/other-post/' }], build: { text: 'Playground' } }],
  steps: [['S', 'd']], projects: [['Proj', '/projects/p/', 'skills', 'Beginner']],
  faq: [['Q?', 'A.']], whatYouGet: [['W', 'd']], notIncluded: 'No live sessions.', author: { name: 'Mamta Chauhan', title: 'Writer', text: 'Text.' },
});
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ev-'));
const evidence = (failed, executed) => JSON.stringify({ code_blocks: { total: executed + failed, executed, skipped: 0, failed } });
fs.writeFileSync(path.join(dir, 'build-rag-app.json'), evidence(0, 3));
fs.writeFileSync(path.join(dir, 'broken-post.json'), evidence(2, 1));
fs.writeFileSync(path.join(dir, 'empty-post.json'), evidence(0, 0));

test('only posts with an evidence file get the Code run tag; text is escaped; topics are capitalised', () => {
  const html = renderCourse(base(), { evidenceDir: dir, pathSlug: 'p' });
  assert.strictEqual((html.match(/Code run<\/span>/g) || []).length, 1);
  assert.match(html, /T &lt;b&gt;/);
  assert.match(html, /G &lt;i&gt;/);
  assert.match(html, /<li>later<span class="c-tag c-tag-plan">Planned<\/span>/);
  assert.match(html, /<ol class="c-flow"/);
  assert.match(html, /Planned<\/span>/);
});

test('the Code run tag needs a run with no failures and at least one executed block', () => {
  const c = base();
  c.modules[0].read = [{ title: 'Broken', url: '/blog/broken-post/' }, { title: 'Empty', url: '/blog/empty-post/' }, { title: 'Good', url: '/blog/build-rag-app/' }];
  const html = renderCourse(c, { evidenceDir: dir, pathSlug: 'p' });
  assert.strictEqual((html.match(/Code run<\/span>/g) || []).length, 1);
});

test('a link that is not a site path or https URL is rejected', () => {
  const c = base();
  c.modules[0].read[0].url = 'javascript:alert(1)';
  assert.throws(() => renderCourse(c, { evidenceDir: dir, pathSlug: 'p' }), /not a site path/);
});

test('missing sections and out-of-order module numbers fail loudly', () => {
  const noFaq = base(); delete noFaq.faq;
  assert.throws(() => validate(noFaq), /faq/);
  const wrong = base(); wrong.modules[0].n = 2;
  assert.throws(() => validate(wrong), /in order/);
});

test('validate names the missing field for steps, author, empty reads and empty groups', () => {
  for (const key of ['steps', 'projects', 'prerequisites', 'author']) {
    const c = base(); delete c[key];
    assert.throws(() => validate(c), new RegExp(key));
  }
  const noReads = base(); noReads.modules[0].read = [];
  assert.throws(() => validate(noReads), /"read"/);
  const noItems = base(); noItems.modules[0].groups[0].items = [];
  assert.throws(() => validate(noItems), /group 1/);
});

test('lesson links use the course page path and pathSlug is required', () => {
  const c = base();
  c.modules[0].groups[0].lessonSlug = 'first';
  const html = renderCourse(c, { evidenceDir: dir, pathSlug: 'llm-engineer' });
  assert.match(html, /href="\/paths\/llm-engineer\/first\/"/);
  assert.doesNotMatch(html, /\/paths\/ai-engineer\//);
  assert.throws(() => renderCourse(c, { evidenceDir: dir }), /pathSlug/);
});
