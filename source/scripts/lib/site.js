const fs   = require('fs');
const path = require('path');

const STUB_MARKER = '<!-- redirect-stub -->';
const URL_PATH_RE = /^\/(?:[a-z0-9][a-z0-9-]*\/)+$/;

const SOURCE_DIRS = [
  ['/blog/roadmap-guides/', 'blog/roadmap-guides'],
  ['/blog/', 'blog/posts'],
  ['/projects/', 'projects/posts'],
  ['/paths/', 'paths'],
];

function frontmatterSlug(raw) {
  const fm = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  const m = fm && fm[1].match(/^slug:\s*["']?([^"'\s]+)["']?\s*$/m);
  return m ? m[1] : undefined;
}

function sourceSlugs(sourceRoot, dir) {
  const abs = path.join(sourceRoot, dir);
  if (!fs.existsSync(abs)) return new Set();
  return new Set(
    fs.readdirSync(abs)
      .filter(f => f.endsWith('.md'))
      .map(f => frontmatterSlug(fs.readFileSync(path.join(abs, f), 'utf8')) || f.slice(0, -3))
  );
}

function createSite({ repoRoot, sourceRoot = path.join(repoRoot, 'source') }) {
  const slugCache = new Map();
  const slugsFor = dir => {
    if (!slugCache.has(dir)) slugCache.set(dir, sourceSlugs(sourceRoot, dir));
    return slugCache.get(dir);
  };
  const htmlFile = urlPath => path.join(repoRoot, urlPath, 'index.html');

  function markdownSource(urlPath) {
    for (const [prefix, dir] of SOURCE_DIRS) {
      if (!urlPath.startsWith(prefix)) continue;
      const slug = urlPath.slice(prefix.length).replace(/\/$/, '');
      if (!slug || slug.includes('/')) continue;
      return { dir, slug, exists: slugsFor(dir).has(slug) };
    }
    return null;
  }

  function isStub(urlPath) {
    const file = htmlFile(urlPath);
    return fs.existsSync(file) && fs.readFileSync(file, 'utf8').includes(STUB_MARKER);
  }

  function isLivePage(urlPath) {
    const src = markdownSource(urlPath);
    if (src) return src.exists && fs.existsSync(htmlFile(urlPath)) && !isStub(urlPath);
    return fs.existsSync(htmlFile(urlPath)) && !isStub(urlPath);
  }

  return { repoRoot, sourceRoot, htmlFile, markdownSource, isStub, isLivePage };
}

module.exports = { STUB_MARKER, URL_PATH_RE, createSite };
