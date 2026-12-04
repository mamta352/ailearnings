#!/usr/bin/env node
/**
 * generate-content-data.js
 * Reads frontmatter from blog posts, project guides, and learning paths,
 * then writes source/src/content-data.js — imported by app.jsx at build time.
 */

const fs   = require('fs');
const path = require('path');

const BLOG_DIR     = path.join(__dirname, '../blog/posts');
const RG_DIR       = path.join(__dirname, '../blog/roadmap-guides');
const PROJECTS_DIR = path.join(__dirname, '../projects/posts');
const PATHS_DIR    = path.join(__dirname, '../paths');
const OUT_FILE     = path.join(__dirname, '../src/content-data.js');
const SEO_MASTER   = path.join(__dirname, '../seo-master.json');

// Load SEO signals for ranking sort
const seoMap = {};
if (fs.existsSync(SEO_MASTER)) {
  const { pages } = JSON.parse(fs.readFileSync(SEO_MASTER, 'utf8'));
  for (const p of pages) {
    if (p.type === 'blog' || p.type === 'roadmap-guide') {
      seoMap[p.slug] = {
        priority:    p.seo?.priority || 'low',
        impressions: p.impressions   || 0,
        ctr_pct:     p.ctr_pct       || 0,
      };
    }
  }
}

const PRIORITY_ORDER = { high: 0, medium: 1, low: 2 };

const FRESH_DAYS = 14;
const FRESH_CUTOFF = new Date(Date.now() - FRESH_DAYS * 86400000).toISOString().slice(0, 10);

function seoSort(a, b) {
  // 0. posts from the last FRESH_DAYS days first, newest first
  const fa = a.date >= FRESH_CUTOFF, fb = b.date >= FRESH_CUTOFF;
  if (fa !== fb) return fa ? -1 : 1;
  if (fa && a.date !== b.date) return b.date.localeCompare(a.date);
  const sa = seoMap[a.slug] || { priority: 'low', impressions: 0, ctr_pct: 0 };
  const sb = seoMap[b.slug] || { priority: 'low', impressions: 0, ctr_pct: 0 };
  // 1. priority high → medium → low
  const pd = PRIORITY_ORDER[sa.priority] - PRIORITY_ORDER[sb.priority];
  if (pd !== 0) return pd;
  // 2. impressions DESC
  const id = sb.impressions - sa.impressions;
  if (id !== 0) return id;
  // 3. ctr_pct ASC (low CTR = needs visibility most)
  return sa.ctr_pct - sb.ctr_pct;
}

function parseFrontmatter(raw) {
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n/);
  if (!match) return {};
  const meta = {};
  match[1].split('\n').forEach(line => {
    const idx = line.indexOf(':');
    if (idx === -1) return;
    const key = line.slice(0, idx).trim();
    let val   = line.slice(idx + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) ||
        (val.startsWith("'") && val.endsWith("'"))) val = val.slice(1, -1);
    meta[key] = val;
  });
  return meta;
}

function readTime(raw) {
  const content = raw.replace(/^---[\s\S]*?---\r?\n/, '');
  const words = content.replace(/[#*`>\[\]()-]/g, '').split(/\s+/).length;
  return Math.max(1, Math.round(words / 220));
}

function formatDate(iso) {
  const d = new Date(iso + 'T00:00:00Z');
  return d.toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' });
}

function readDir(dir, ext = '.md') {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter(f => f.endsWith(ext)).sort();
}

// ── Blog posts ──────────────────────────────────────────────────────────────
const blogPosts = readDir(BLOG_DIR).map(file => {
  const raw  = fs.readFileSync(path.join(BLOG_DIR, file), 'utf8');
  const meta = parseFrontmatter(raw);
  return {
    slug:         meta.slug || file.replace('.md', ''),
    title:        meta.title || '',
    description:  meta.description || '',
    date:         meta.date || '2026-03-10',
    date_display: formatDate(meta.date || '2026-03-10'),
    mins:         readTime(raw),
  };
}).sort(seoSort);

// ── Roadmap guides ──────────────────────────────────────────────────────────
const roadmapGuides = readDir(RG_DIR).map(file => {
  const raw  = fs.readFileSync(path.join(RG_DIR, file), 'utf8');
  const meta = parseFrontmatter(raw);
  return {
    slug:         meta.slug || file.replace('.md', ''),
    title:        meta.title || '',
    description:  meta.description || '',
    date:         meta.date || '2026-03-10',
    date_display: formatDate(meta.date || '2026-03-10'),
    mins:         readTime(raw),
  };
}).sort((a, b) => b.date.localeCompare(a.date));

// ── Projects ────────────────────────────────────────────────────────────────
const projects = readDir(PROJECTS_DIR).map(file => {
  const raw  = fs.readFileSync(path.join(PROJECTS_DIR, file), 'utf8');
  const meta = parseFrontmatter(raw);
  return {
    slug:        meta.slug || file.replace('.md', ''),
    title:       meta.title || '',
    description: meta.description || '',
    level:       meta.level || 'Beginner',
    time:        meta.time || '',
    stack:       meta.stack || '',
  };
});

// Sort by level order
const levelOrder = { 'Beginner': 0, 'Intermediate': 1, 'Advanced': 2 };
projects.sort((a, b) => (levelOrder[a.level] ?? 3) - (levelOrder[b.level] ?? 3));

// ── Paths ───────────────────────────────────────────────────────────────────
const paths = readDir(PATHS_DIR).map(file => {
  const raw  = fs.readFileSync(path.join(PATHS_DIR, file), 'utf8');
  const meta = parseFrontmatter(raw);
  return {
    slug:        meta.slug || file.replace('.md', ''),
    title:       meta.title || '',
    description: meta.description || '',
    timeline:    meta.timeline || '',
    salary:      meta.salary || '',
    demand:      meta.demand || '',
  };
});

// ── Write output ────────────────────────────────────────────────────────────
const output = `// AUTO-GENERATED by generate-content-data.js — do not edit manually
const BLOG_POSTS = ${JSON.stringify(blogPosts, null, 2)};
const ROADMAP_GUIDES = ${JSON.stringify(roadmapGuides, null, 2)};
const PROJECT_LIST = ${JSON.stringify(projects, null, 2)};
const PATH_LIST = ${JSON.stringify(paths, null, 2)};
`;

fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
fs.writeFileSync(OUT_FILE, output, 'utf8');
console.log(`✓ content-data.js — ${blogPosts.length} posts, ${roadmapGuides.length} guides, ${projects.length} projects, ${paths.length} paths`);
