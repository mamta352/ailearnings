const test   = require('node:test');
const assert = require('node:assert');
const fs     = require('fs');
const os     = require('os');
const path   = require('path');
const { createSite } = require('../scripts/lib/site');
const { validateRedirects, writeStubs, stubHtml } = require('../scripts/lib/redirects');
const { checkLinks, extractLinks } = require('../scripts/lib/links');

function fixture() {
  const repoRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'site-'));
  const put = (rel, body) => {
    fs.mkdirSync(path.dirname(path.join(repoRoot, rel)), { recursive: true });
    fs.writeFileSync(path.join(repoRoot, rel), body);
  };
  put('source/blog/posts/keeper.md', '---\nslug: "keeper"\n---\nbody');
  put('blog/keeper/index.html', '<html>keeper</html>');
  put('source/blog/posts/old-still-here.md', '---\nslug: "old-still-here"\n---\nbody');
  put('blog/old-still-here/index.html', '<html>old</html>');
  put('blog/removed/index.html', '<html>stale</html>');
  put('langchain-tutorial/index.html', '<html>landing</html>');
  return { repoRoot, put, site: createSite({ repoRoot }) };
}

test('accepts a redirect to a live post and writes a stub with canonical and refresh', () => {
  const { site, repoRoot } = fixture();
  const redirects = { '/blog/removed/': '/blog/keeper/' };
  assert.deepStrictEqual(validateRedirects(redirects, site), []);
  assert.strictEqual(writeStubs(redirects, site), 1);
  const html = fs.readFileSync(path.join(repoRoot, 'blog/removed/index.html'), 'utf8');
  assert.match(html, /rel="canonical" href="https:\/\/ailearnings\.in\/blog\/keeper\/"/);
  assert.match(html, /http-equiv="refresh" content="0; url=https:\/\/ailearnings\.in\/blog\/keeper\/"/);
  assert.doesNotMatch(html, /noindex/);
  assert.strictEqual(site.isStub('/blog/removed/'), true);
  assert.strictEqual(writeStubs(redirects, site), 0, 'second run is a no-op');
});

test('rejects chains, self redirects, missing targets and malformed paths', () => {
  const { site } = fixture();
  const errors = validateRedirects({
    '/blog/a/': '/blog/b/',
    '/blog/b/': '/blog/keeper/',
    '/blog/c/': '/blog/c/',
    '/blog/d/': '/blog/missing/',
    'blog/e': '/blog/keeper/',
    '/blog/f/': 42,
  }, site);
  assert.ok(errors.some(e => e.includes('/blog/a/') && e.includes('chain')));
  assert.ok(errors.some(e => e.includes('/blog/c/') && e.includes('itself')));
  assert.ok(errors.some(e => e.includes('/blog/d/') && e.includes('not a live page')));
  assert.ok(errors.some(e => e.startsWith('blog/e')));
  assert.ok(errors.some(e => e.startsWith('/blog/f/')));
});

test('rejects a redirect whose markdown source still exists', () => {
  const { site } = fixture();
  const errors = validateRedirects({ '/blog/old-still-here/': '/blog/keeper/' }, site);
  assert.ok(errors.some(e => e.includes('still exists')));
});

test('a redirect target that is another stub is not live', () => {
  const { site, repoRoot } = fixture();
  fs.writeFileSync(path.join(repoRoot, 'blog/removed/index.html'), stubHtml('/blog/keeper/'));
  const errors = validateRedirects({ '/blog/x/': '/blog/removed/' }, site);
  assert.ok(errors.some(e => e.includes('not a live page')));
});

test('link check flags links to redirects and to missing pages, accepts live ones', () => {
  const { site, put } = fixture();
  put('source/blog/posts/linker.md', [
    '---\nslug: "linker"\n---',
    '[ok](/blog/keeper/) [landing](https://ailearnings.in/langchain-tutorial/)',
    '[redirected](/blog/removed/) [gone](/blog/nope/) [asset](/dist/app.css)',
    '<a href="/blog/keeper/#faq">anchor</a>',
  ].join('\n'));
  const problems = checkLinks({ site, redirects: { '/blog/removed/': '/blog/keeper/' } });
  assert.strictEqual(problems.length, 2);
  assert.ok(problems.some(p => p.includes('/blog/removed/ is a redirect')));
  assert.ok(problems.some(p => p.includes('/blog/nope/ does not exist')));
});

test('extractLinks skips templated and external links', () => {
  const links = extractLinks('[a](/blog/${slug}/) [b](https://example.com/x/) <a href="/blog/real/">r</a>');
  assert.deepStrictEqual(links.map(l => l.path), ['/blog/real/']);
});

test('course data links are read from "url" keys only in course files', () => {
  const json = '{"read":[{"title":"A","url":"/blog/real/"}],"build":{"url":"https://ailearnings.in/projects/p/"}}';
  assert.deepStrictEqual(extractLinks(json, { course: true }).map(l => l.path), ['/blog/real/', '/projects/p/']);
  assert.deepStrictEqual(extractLinks('{"url": "/v1/chat/completions"}'), []);
});

test('link check flags course project links to redirects and missing pages', () => {
  const { site, put } = fixture();
  put('projects/live/index.html', '<html>live</html>');
  put('source/projects/posts/live.md', '---\nslug: "live"\n---\nbody');
  put('source/paths/demo.course.json', JSON.stringify({
    modules: [],
    projects: [['Live', '/projects/live/', 's', 'Beginner'], ['Moved', '/blog/removed/', 's', 'Beginner'], ['Gone', '/projects/nope/', 's', 'Beginner']],
  }));
  const problems = checkLinks({ site, redirects: { '/blog/removed/': '/blog/keeper/' } });
  assert.strictEqual(problems.length, 2, problems.join('\n'));
  assert.ok(problems.some(p => p.includes('"Moved" links to redirect /blog/removed/')));
  assert.ok(problems.some(p => p.includes('"Gone" links to /projects/nope/, which does not exist')));
});
