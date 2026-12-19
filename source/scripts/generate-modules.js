#!/usr/bin/env node
/**
 * generate-modules.js
 * Renders module lessons (source/modules/<path>/<slug>.md) to /paths/<path>/<slug>/index.html
 * using templates/module.html. A lesson must be listed in paths/<path>.course.json
 * (a section's lessonSlug) so the course page and the lesson agree.
 *
 * Usage: node scripts/generate-modules.js
 */
const fs = require('fs');
const path = require('path');
const { marked } = require('./lib/markdown');
const { DEFAULT_BIO, initialOf, aiNote, esc } = require('./lib/byline');
const { splitFrontmatter, parseFrontmatter } = require('./lib/post');
const { moduleRefs, sectionLabel, lessonNavHtml } = require('./lib/modules');
const { assertSlug, assertTemplatePlaceholders } = require('./lib/pages');

const SOURCE = path.resolve(__dirname, '..');
const ROOT = path.resolve(SOURCE, '..');
const MODULES_DIR = path.join(SOURCE, 'modules');

const formatDate = iso => new Date(iso + 'T00:00:00Z').toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' });
const readMinutes = md => Math.max(1, Math.round(md.replace(/[#*`>\[\]()-]/g, '').split(/\s+/).length / 220));

function renderLesson({ template, css, course, pathSlug, meta, body }) {
  for (const key of ['title', 'description', 'slug', 'date']) {
    if (!meta[key]) throw new Error(`lesson is missing "${key}"`);
  }
  const ref = moduleRefs(course, meta.slug);
  const canonical = `https://ailearnings.in/paths/${pathSlug}/${meta.slug}/`;
  const authorName = meta.author || 'Mamta Chauhan';
  const updatedAt = meta.updatedAt || meta.date;
  const updatedMeta = updatedAt !== meta.date
    ? `<span class="sep">·</span><span>Updated <time datetime="${updatedAt}">${formatDate(updatedAt)}</time></span>` : '';
  const article = JSON.stringify({
    '@context': 'https://schema.org', '@type': 'Article', headline: meta.title, description: meta.description,
    url: canonical, datePublished: meta.date, dateModified: updatedAt,
    author: { '@type': 'Person', name: authorName, url: 'https://ailearnings.in/about/' },
    publisher: { '@type': 'Organization', name: 'AI Learning Hub', url: 'https://ailearnings.in/' },
    mainEntityOfPage: { '@type': 'WebPage', '@id': canonical },
  }, null, 2);
  const breadcrumb = JSON.stringify({
    '@context': 'https://schema.org', '@type': 'BreadcrumbList',
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://ailearnings.in/' },
      { '@type': 'ListItem', position: 2, name: 'Learning Paths', item: 'https://ailearnings.in/paths/' },
      { '@type': 'ListItem', position: 3, name: course.headline, item: `https://ailearnings.in/paths/${pathSlug}/` },
      { '@type': 'ListItem', position: 4, name: meta.title, item: canonical },
    ],
  }, null, 2);

  const fill = {
    TITLE: esc(meta.title),
    TITLE_SHORT: esc(meta.title.length > 50 ? meta.title.slice(0, 47) + '…' : meta.title),
    DESCRIPTION: esc(meta.description),
    CANONICAL: canonical,
    DATE: meta.date,
    DATE_DISPLAY: formatDate(meta.date),
    READ_TIME: String(readMinutes(body)),
    AUTHOR_NAME: esc(authorName),
    AUTHOR_TITLE: esc(meta.authorTitle || 'Content Creator and AI Enthusiast'),
    AUTHOR_INITIALS: authorName.split(' ').map(w => w[0]).join('').slice(0, 2).toUpperCase(),
    AUTHOR_INITIAL: initialOf(authorName),
    AUTHOR_BIO: esc(meta.authorBio || DEFAULT_BIO),
    AI_NOTE: aiNote({ meta, authorName, formatDate }),
    UPDATED_META: updatedMeta,
    MODULE_LABEL: esc(sectionLabel(ref)),
    NEXT_MODULE: lessonNavHtml(course, ref, pathSlug),
    ARTICLE_SCHEMA: article,
    BREADCRUMB_SCHEMA: breadcrumb,
  };
  assertTemplatePlaceholders(template, new Set([...Object.keys(fill), 'CONTENT', 'INLINE_CSS']), `lesson "${meta.slug}"`);
  let html = template;
  for (const [key, value] of Object.entries(fill)) html = html.split(`{{${key}}}`).join(value);
  html = html.split('{{CONTENT}}').join(marked.parse(body)).split('{{INLINE_CSS}}').join(css);
  html = html.replace(/(<link[^>]*fonts\.bunny\.net[^>]*)\bmedia="all"([^>]*>)/, '$1media="print"$2');
  return html;
}

function pathDirs(modulesDir) {
  if (!fs.existsSync(modulesDir)) return [];
  return fs.readdirSync(modulesDir, { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name).sort();
}

function main() {
  const template = fs.readFileSync(path.join(SOURCE, 'templates/module.html'), 'utf8');
  const css = fs.readFileSync(path.join(ROOT, 'dist/app.css'), 'utf8');
  let count = 0;
  for (const pathSlug of pathDirs(MODULES_DIR)) {
    const courseFile = path.join(SOURCE, 'paths', `${pathSlug}.course.json`);
    if (!fs.existsSync(courseFile)) throw new Error(`modules/${pathSlug} has lessons but paths/${pathSlug}.course.json does not exist`);
    const course = JSON.parse(fs.readFileSync(courseFile, 'utf8'));
    for (const file of fs.readdirSync(path.join(MODULES_DIR, pathSlug)).filter(f => f.endsWith('.md')).sort()) {
      const { fm, body } = splitFrontmatter(fs.readFileSync(path.join(MODULES_DIR, pathSlug, file), 'utf8'));
      const meta = parseFrontmatter(fm);
      assertSlug(meta.slug, path.basename(file, '.md'));
      const html = renderLesson({ template, css, course, pathSlug, meta, body });
      const outDir = path.join(ROOT, 'paths', pathSlug, meta.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), html, 'utf8');
      console.log(`   ✓ paths/${pathSlug}/${meta.slug}/index.html`);
      count++;
    }
  }
  console.log(`✓ modules — ${count} lesson(s) generated`);
}

if (require.main === module) main();
module.exports = { renderLesson, pathDirs };
