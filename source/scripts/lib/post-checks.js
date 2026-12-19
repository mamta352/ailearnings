const { splitFrontmatter, parseFrontmatter, extractCodeBlocks, stripCode } = require('./post');

const LIMITS = { title: 60, description: 155 };
const BANNED = [
  /\bin today'?s (?:fast[- ]moving|digital|ever[- ]changing)/i,
  /\bever[- ]evolving\b/i,
  /\blet'?s (?:dive|delve)\b/i,
  /\bdelve\b/i,
  /\b(?:game[- ]changer|cutting[- ]edge|seamless(?:ly)?|empower(?:s|ing)?|unlock(?:s|ing)? the power|holistic)\b/i,
  /\bit is important to note\b/i,
  /\bleverag(?:e|es|ing)\b/i,
];
const SECTION_RULES = [
  { name: 'FAQ', re: /^##\s+(?:frequently asked questions|faq)\b/im },
  { name: 'Key Takeaways', re: /^##\s+key takeaways\b/im },
  { name: 'What to Learn Next or Go deeper', re: /^##\s+(?:what to learn next|go deeper)\b/im },
];

function faqCount(body) {
  const m = body.match(/^##\s+(?:frequently asked questions|faq)\b[^\n]*\n([\s\S]*?)(?=^##\s|\s*$(?![\s\S]))/im);
  if (!m) return 0;
  return (m[1].match(/^\*\*[^*\n]+\?\*\*/gm) || []).length + (m[1].match(/^###\s+.+\?\s*$/gm) || []).length;
}

function checkPost({ file, raw, type = 'post' }) {
  const errors = [];
  const warnings = [];
  const err = (rule, msg, line) => errors.push({ rule, msg, line });
  const warn = (rule, msg, line) => warnings.push({ rule, msg, line });

  const { fm, body, bodyOffset } = splitFrontmatter(raw);
  if (fm === null) {
    err('frontmatter', 'missing frontmatter block');
    return { file, errors, warnings };
  }
  const meta = parseFrontmatter(fm);
  for (const key of ['title', 'description', 'slug', 'date']) {
    if (!meta[key]) err('frontmatter', `missing "${key}"`);
  }
  const fileSlug = file.replace(/^.*\//, '').replace(/\.md$/, '');
  if (meta.slug && meta.slug !== fileSlug) err('slug', `slug "${meta.slug}" does not match file name "${fileSlug}"`);

  for (const field of ['title', 'description']) {
    const v = meta[field];
    if (!v) continue;
    if (v.length > LIMITS[field]) err(field, `${field} is ${v.length} characters, limit is ${LIMITS[field]}`);
    if (/['’]/.test(v)) err(`${field}-apostrophe`, `${field} contains an apostrophe, which breaks seo:apply`);
  }
  if (meta.keywords && !/^\[.*\]$/.test(meta.keywords)) err('keywords', 'keywords must be a one-line JSON array');

  const { blocks, unclosed } = extractCodeBlocks(body, bodyOffset);
  if (unclosed) err('code-fence', 'code fence opened here is never closed', unclosed);

  if (type === 'post') {
    const text = stripCode(body);
    for (const rule of SECTION_RULES) {
      if (!rule.re.test(text)) warn('section', `missing section: ${rule.name}`);
    }
    const q = faqCount(text);
    if (SECTION_RULES[0].re.test(text) && (q < 5 || q > 7)) warn('faq', `FAQ has ${q} questions, expected 5 to 7`);
  }

  const python = blocks.filter(b => ['python', 'py'].includes(b.lang));
  if (python.length && !/\*\*Tested with:?\*\*/i.test(body)) {
    warn('tested-with', `${python.length} Python block(s) but no "**Tested with:**" line saying what was run`);
  }
  const testedLine = (body.match(/\*\*Tested with:?\*\*.*/i) || [''])[0];
  if (python.some(b => b.skip) && testedLine && !/not (been )?(run|executed)|did not run|were not|was not/i.test(testedLine)) {
    warn('tested-with', 'blocks are marked no-run but the "Tested with" line does not say what was not run');
  }

  const prose = stripCode(body);
  prose.split('\n').forEach((line, i) => {
    for (const re of BANNED) {
      const m = line.match(re);
      if (m) warn('style', `phrase "${m[0]}" reads as filler; say it plainly`, i + 1 + bodyOffset);
    }
  });
  const words = (prose.match(/\S+/g) || []).length;
  const dashes = (prose.match(/—/g) || []).length;
  if (words > 300 && dashes / words > 0.008) warn('style', `${dashes} em dashes in ${words} words; vary the punctuation`);

  return { file, errors, warnings, meta };
}

async function checkExternalLinks(raw, { timeoutMs = 8000, fetchImpl = fetch } = {}) {
  const urls = [...new Set([...raw.matchAll(/\]\((https?:\/\/[^)\s]+)\)/g)].map(m => m[1]))];
  const results = [];
  for (const url of urls) {
    try {
      const res = await fetchImpl(url, { method: 'HEAD', redirect: 'follow', signal: AbortSignal.timeout(timeoutMs) });
      if (res.status === 405 || res.status === 403) {
        const get = await fetchImpl(url, { method: 'GET', redirect: 'follow', signal: AbortSignal.timeout(timeoutMs) });
        results.push({ url, status: get.status, ok: get.ok });
      } else {
        results.push({ url, status: res.status, ok: res.ok });
      }
    } catch (e) {
      results.push({ url, status: 0, ok: false, error: e.name });
    }
  }
  return results;
}

module.exports = { checkPost, checkExternalLinks, LIMITS };
