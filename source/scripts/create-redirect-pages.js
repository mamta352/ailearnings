#!/usr/bin/env node
/**
 * create-redirect-pages.js
 * Writes a redirect stub (canonical + meta refresh + JS fallback) at every
 * old path listed in source/redirects.json. GitHub Pages has no server-side
 * 301, so this is the closest equivalent.
 *
 * redirects.json maps full URL paths: { "/blog/old-slug/": "/blog/new-slug/" }
 *
 * Usage: node scripts/create-redirect-pages.js
 */
const path = require('path');
const { createSite } = require('./lib/site');
const { readRedirects, validateRedirects, writeStubs } = require('./lib/redirects');

const repoRoot = path.resolve(__dirname, '../..');
const site = createSite({ repoRoot });
const redirects = readRedirects(path.join(__dirname, '../redirects.json'));

const errors = validateRedirects(redirects, site);
if (errors.length) {
  console.error(`✗ redirects.json has ${errors.length} problem(s):`);
  errors.forEach(e => console.error(`  - ${e}`));
  process.exit(1);
}

const written = writeStubs(redirects, site);
console.log(`✓ redirects — ${Object.keys(redirects).length} configured, ${written} stub(s) written`);
