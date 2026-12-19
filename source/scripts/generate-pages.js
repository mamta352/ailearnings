#!/usr/bin/env node
/**
 * generate-pages.js
 * Renders standalone markdown pages (source/pages/*.md) to /<slug>/index.html
 * using templates/page.html. Used for About and other plain content pages.
 *
 * Usage: node scripts/generate-pages.js
 */
const fs = require('fs');
const path = require('path');
const { marked } = require('marked');
const { splitFrontmatter, parseFrontmatter } = require('./lib/post');
const { renderPage, assertSlug } = require('./lib/pages');

const SOURCE = path.resolve(__dirname, '..');
const ROOT = path.resolve(SOURCE, '..');
const PAGES_DIR = path.join(SOURCE, 'pages');

const template = fs.readFileSync(path.join(SOURCE, 'templates/page.html'), 'utf8');
const css = fs.readFileSync(path.join(ROOT, 'dist/app.css'), 'utf8');

const files = fs.existsSync(PAGES_DIR) ? fs.readdirSync(PAGES_DIR).filter(f => f.endsWith('.md')).sort() : [];
for (const file of files) {
  const { fm, body } = splitFrontmatter(fs.readFileSync(path.join(PAGES_DIR, file), 'utf8'));
  const meta = parseFrontmatter(fm);
  assertSlug(meta.slug, path.basename(file, '.md'), { reserved: true });
  const html = renderPage({ template, meta, html: marked.parse(body), css });
  const outDir = path.join(ROOT, meta.slug);
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, 'index.html'), html, 'utf8');
  console.log(`✓ ${meta.slug}/index.html`);
}
console.log(`✓ pages — ${files.length} generated`);
