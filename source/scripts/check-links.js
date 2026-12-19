#!/usr/bin/env node
/**
 * check-links.js
 * Fails when an internal link in markdown, app.jsx or generate-static.js
 * points to a missing page or to a redirect stub.
 *
 * Usage: node scripts/check-links.js
 */
const path = require('path');
const { createSite } = require('./lib/site');
const { readRedirects, validateRedirects } = require('./lib/redirects');
const { checkLinks } = require('./lib/links');

const repoRoot = path.resolve(__dirname, '../..');
const site = createSite({ repoRoot });
const redirects = readRedirects(path.join(__dirname, '../redirects.json'));

const problems = [...validateRedirects(redirects, site), ...checkLinks({ site, redirects })];
if (problems.length) {
  console.error(`✗ ${problems.length} link problem(s):`);
  problems.forEach(p => console.error(`  - ${p}`));
  process.exit(1);
}
console.log('✓ no broken or redirected internal links');
