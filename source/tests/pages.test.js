const test   = require('node:test');
const assert = require('node:assert');
const { aiNote, initialOf, DEFAULT_BIO } = require('../scripts/lib/byline');
const { assertSlug, renderPage, formatDate } = require('../scripts/lib/pages');

const tpl = '<title>{{TITLE}}</title><link rel="canonical" href="{{CANONICAL}}"><meta content="{{DESCRIPTION}}"><style>{{INLINE_CSS}}</style><s>{{ARTICLE_SCHEMA}}{{BREADCRUMB_SCHEMA}}</s><nav>{{TITLE_SHORT}}</nav><main>{{CONTENT}}</main>';

test('AI note says drafted with AI, and adds a review only when reviewedOn is set', () => {
  const plain = aiNote({ meta: {}, authorName: 'Mamta Chauhan', formatDate });
  assert.match(plain, /^Drafted with AI assistance\. <a href="\/about\/#how">/);
  assert.doesNotMatch(plain, /Reviewed by/);
  const reviewed = aiNote({ meta: { reviewedOn: '2026-12-08' }, authorName: 'Mamta Chauhan', formatDate });
  assert.match(reviewed, /Reviewed by Mamta Chauhan on December 8, 2026\./);
  const other = aiNote({ meta: { reviewedOn: '2026-12-08', reviewedBy: 'A <b>' }, authorName: 'X', formatDate });
  assert.match(other, /Reviewed by A &lt;b&gt;/);
});

test('a malformed reviewedOn date is rejected, not published', () => {
  assert.throws(() => aiNote({ meta: { reviewedOn: 'yesterday' }, authorName: 'X', formatDate }), /YYYY-MM-DD/);
});

test('initial comes from the author name; the default bio makes no unverifiable claims', () => {
  assert.strictEqual(initialOf('mamta Chauhan'), 'M');
  assert.doesNotMatch(DEFAULT_BIO, /passionate|cutting-edge|fast-moving/i);
});

test('renderPage fills every placeholder and keeps code characters in content intact', () => {
  const out = renderPage({ template: tpl, meta: { title: 'About', description: 'd "q"', slug: 'about' }, html: '<p>$& and $1</p>', css: 'a{}' });
  assert.match(out, /https:\/\/ailearnings\.in\/about\//);
  assert.match(out, /<p>\$& and \$1<\/p>/);
  assert.doesNotMatch(out, /\{\{/);
});

test('renderPage fails on missing metadata or an unfilled placeholder', () => {
  assert.throws(() => renderPage({ template: tpl, meta: { title: 'x', slug: 's' }, html: '', css: '' }), /description/);
  assert.throws(() => renderPage({ template: tpl + '{{NOPE}}', meta: { title: 'x', description: 'd', slug: 's' }, html: '', css: '' }), /NOPE/);
});

test('lesson or page text that looks like a placeholder does not fail the build', () => {
  const out = renderPage({ template: tpl, meta: { title: 'About', description: 'd', slug: 'about' }, html: '<code>{{API_KEY}} and f"{{NAME}}"</code>', css: '' });
  assert.match(out, /\{\{API_KEY\}\}/);
});

test('a title containing replacement patterns is kept as written', () => {
  const out = renderPage({ template: tpl, meta: { title: 'Costs $& and $1', description: 'd', slug: 'about' }, html: '', css: '' });
  assert.match(out, /Costs \$&amp; and \$1/);
});

test('assertSlug accepts plain slugs and rejects traversal, case, mismatches and reserved names', () => {
  assert.doesNotThrow(() => assertSlug('rag-ingestion', 'rag-ingestion'));
  assert.throws(() => assertSlug('../../blog/index'), /lowercase/);
  assert.throws(() => assertSlug('Bad_Slug'), /lowercase/);
  assert.throws(() => assertSlug('one', 'two'), /file name/);
  assert.throws(() => assertSlug('blog', 'blog', { reserved: true }), /reserved/);
  assert.doesNotThrow(() => assertSlug('blog', 'blog'));
});
