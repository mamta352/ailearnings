const fs   = require('fs');
const path = require('path');

const SITE_RE = /^https:\/\/ailearnings\.in/;
const COURSE_URL_RE = /"url"\s*:\s*"((?:https:\/\/ailearnings\.in)?\/[^"]*)"/g;
const LINK_RES = [
  /\]\(\s*((?:https:\/\/ailearnings\.in)?\/[^)\s]*)/g,
  /href=["']((?:https:\/\/ailearnings\.in)?\/[^"']*)["']/g,
];

function normalise(raw) {
  if (raw.includes('${') || raw.includes('{')) return null;
  const p = raw.replace(SITE_RE, '').split(/[?#]/)[0];
  if (!p.startsWith('/') || p.startsWith('//')) return null;
  if (path.extname(p)) return null;
  return p.endsWith('/') ? p : p + '/';
}

function extractLinks(text, { course = false } = {}) {
  const found = [];
  const lines = text.split('\n');
  lines.forEach((line, i) => {
    for (const re of course ? [COURSE_URL_RE] : LINK_RES) {
      re.lastIndex = 0;
      for (const m of line.matchAll(re)) {
        const p = normalise(m[1]);
        if (p) found.push({ line: i + 1, path: p });
      }
    }
  });
  return found;
}

function listFiles(sourceRoot) {
  const mdDirs = ['blog/posts', 'blog/roadmap-guides', 'projects/posts', 'paths'];
  const files = [];
  for (const d of mdDirs) {
    const abs = path.join(sourceRoot, d);
    if (!fs.existsSync(abs)) continue;
    for (const f of fs.readdirSync(abs)) if (f.endsWith('.md')) files.push(path.join(abs, f));
  }
  const modulesRoot = path.join(sourceRoot, 'modules');
  const moduleDirs = fs.existsSync(modulesRoot)
    ? fs.readdirSync(modulesRoot, { withFileTypes: true }).filter(e => e.isDirectory()).map(e => path.join('modules', e.name))
    : [];
  for (const d of ['pages', ...moduleDirs]) {
    const abs = path.join(sourceRoot, d);
    if (!fs.existsSync(abs)) continue;
    for (const f of fs.readdirSync(abs)) if (f.endsWith('.md')) files.push(path.join(abs, f));
  }
  const pathsAbs = path.join(sourceRoot, 'paths');
  if (fs.existsSync(pathsAbs)) {
    for (const f of fs.readdirSync(pathsAbs)) if (f.endsWith('.course.json')) files.push(path.join(pathsAbs, f));
  }
  for (const f of ['app.jsx', 'scripts/generate-static.js']) {
    const abs = path.join(sourceRoot, f);
    if (fs.existsSync(abs)) files.push(abs);
  }
  return files;
}

function checkLinks({ site, redirects }) {
  const problems = [];
  for (const file of listFiles(site.sourceRoot)) {
    const rel = path.relative(site.sourceRoot, file);
    for (const { line, path: p } of extractLinks(fs.readFileSync(file, 'utf8'), { course: file.endsWith('.course.json') })) {
      if (Object.hasOwn(redirects, p)) {
        problems.push(`${rel}:${line} ${p} is a redirect; link to ${redirects[p]} instead`);
      } else if (!site.isLivePage(p)) {
        problems.push(`${rel}:${line} ${p} does not exist`);
      }
    }
    if (file.endsWith('.course.json')) {
      const pathSlug = path.basename(file, '.course.json');
      const course = JSON.parse(fs.readFileSync(file, 'utf8'));
      for (const [name, url] of course.projects || []) {
        const p = normalise(url);
        if (!p) continue;
        if (Object.hasOwn(redirects, p)) problems.push(`${rel} project "${name}" links to redirect ${p}; link to ${redirects[p]} instead`);
        else if (!site.isLivePage(p)) problems.push(`${rel} project "${name}" links to ${p}, which does not exist`);
      }
      for (const g of course.modules.flatMap(m => m.groups)) {
        if (g.lessonSlug && !site.isLivePage(`/paths/${pathSlug}/${g.lessonSlug}/`)) {
          problems.push(`${rel} lessonSlug "${g.lessonSlug}" has no generated lesson at /paths/${pathSlug}/${g.lessonSlug}/`);
        }
      }
    }
  }
  return problems;
}

module.exports = { extractLinks, checkLinks };
