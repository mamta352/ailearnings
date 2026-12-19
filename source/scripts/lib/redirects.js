const fs   = require('fs');
const path = require('path');
const { STUB_MARKER, URL_PATH_RE } = require('./site');

const SITE = 'https://ailearnings.in';

function readRedirects(file) {
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(`${file}: must be a JSON object mapping old paths to new paths`);
  }
  return raw;
}

function validateRedirects(redirects, site) {
  const errors = [];
  for (const [from, to] of Object.entries(redirects)) {
    if (!URL_PATH_RE.test(from)) errors.push(`${from}: source must look like /blog/slug/`);
    if (typeof to !== 'string' || !URL_PATH_RE.test(to)) {
      errors.push(`${from}: target must look like /blog/slug/, got ${JSON.stringify(to)}`);
      continue;
    }
    if (from === to) errors.push(`${from}: redirects to itself`);
    if (Object.hasOwn(redirects, to)) errors.push(`${from}: target ${to} is itself a redirect (chain)`);
    else if (!site.isLivePage(to)) errors.push(`${from}: target ${to} is not a live page`);
    const src = site.markdownSource(from);
    if (src && src.exists) {
      errors.push(`${from}: markdown source ${src.dir}/${src.slug}.md still exists; fold in its content and delete it first`);
    }
  }
  return errors;
}

function stubHtml(to) {
  const url = SITE + to;
  return `<!DOCTYPE html>
${STUB_MARKER}
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Moved</title>
  <link rel="canonical" href="${url}">
  <meta http-equiv="refresh" content="0; url=${url}">
  <script>window.location.replace(${JSON.stringify(url)});</script>
</head>
<body>
  <p>This page has moved to <a href="${url}">${url}</a>.</p>
</body>
</html>
`;
}

function writeStubs(redirects, site) {
  let written = 0;
  for (const [from, to] of Object.entries(redirects)) {
    const file = site.htmlFile(from);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const html = stubHtml(to);
    if (fs.existsSync(file) && fs.readFileSync(file, 'utf8') === html) continue;
    fs.writeFileSync(file, html, 'utf8');
    written++;
  }
  return written;
}

module.exports = { readRedirects, validateRedirects, stubHtml, writeStubs };
