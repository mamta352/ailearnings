const { esc } = require('./byline');

const RESERVED_SLUGS = new Set(['blog', 'paths', 'projects', 'source', 'dist', 'docs', 'roadmap', 'node_modules', 'assets']);

function assertSlug(slug, fileBase, { reserved = false } = {}) {
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) throw new Error(`slug "${slug}" must be lowercase letters, digits and hyphens`);
  if (fileBase !== undefined && slug !== fileBase) throw new Error(`slug "${slug}" must match its file name "${fileBase}"`);
  if (reserved && RESERVED_SLUGS.has(slug)) throw new Error(`slug "${slug}" is reserved for an existing site section`);
}

function assertTemplatePlaceholders(template, known, label) {
  const unknown = [...template.matchAll(/\{\{([A-Z_]+)\}\}/g)].map(m => m[1]).find(n => !known.has(n));
  if (unknown) throw new Error(`unfilled placeholder {{${unknown}}} in ${label}`);
}

function formatDate(iso) {
  return new Date(iso + 'T00:00:00Z').toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' });
}

function renderPage({ template, meta, html, css }) {
  for (const key of ['title', 'description', 'slug']) {
    if (!meta[key]) throw new Error(`page is missing "${key}"`);
  }
  const url = `https://ailearnings.in/${meta.slug}/`;
  const title = meta.title;
  const schema = JSON.stringify({
    '@context': 'https://schema.org',
    '@type': 'AboutPage',
    name: title,
    description: meta.description,
    url,
    dateModified: meta.updatedAt || undefined,
    publisher: { '@type': 'Organization', name: 'AI Learning Hub', url: 'https://ailearnings.in/' },
  }, null, 2);
  const breadcrumb = JSON.stringify({
    '@context': 'https://schema.org',
    '@type': 'BreadcrumbList',
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://ailearnings.in/' },
      { '@type': 'ListItem', position: 2, name: title, item: url },
    ],
  }, null, 2);

  assertTemplatePlaceholders(template, new Set(['TITLE', 'TITLE_SHORT', 'DESCRIPTION', 'CANONICAL', 'CONTENT', 'INLINE_CSS', 'ARTICLE_SCHEMA', 'BREADCRUMB_SCHEMA']), `page "${meta.slug}"`);
  let out = template
    .replace(/\{\{TITLE\}\}/g, () => esc(title))
    .replace(/\{\{TITLE_SHORT\}\}/g, () => esc(title.length > 50 ? title.slice(0, 47) + '…' : title))
    .replace(/\{\{DESCRIPTION\}\}/g, () => esc(meta.description))
    .replace(/\{\{CANONICAL\}\}/g, () => url)
    .replace(/\{\{CONTENT\}\}/g, () => html)
    .replace(/\{\{INLINE_CSS\}\}/g, () => css)
    .replace(/\{\{ARTICLE_SCHEMA\}\}/g, () => schema)
    .replace(/\{\{BREADCRUMB_SCHEMA\}\}/, () => breadcrumb);
  out = out.replace(/(<link[^>]*fonts\.bunny\.net[^>]*)\bmedia="all"([^>]*>)/, '$1media="print"$2');
  return out;
}

module.exports = { renderPage, formatDate, assertSlug, assertTemplatePlaceholders };
