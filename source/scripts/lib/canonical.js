const fs   = require('fs');
const path = require('path');

const SITE = 'https://ailearnings.in';
const SITE_ROOT = path.resolve(__dirname, '../../..');

function frontmatterCanonical(raw) {
  const fm = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n/);
  if (!fm) return undefined;
  const m = fm[1].match(/^canonical:\s*["']?([^"'\s]+)["']?\s*$/m);
  return m ? m[1] : undefined;
}

function resolveCanonical(override, selfUrl, file) {
  if (!override) return selfUrl;
  if (!/^https:\/\/ailearnings\.in\/([a-z0-9-]+\/)+$/.test(override)) {
    throw new Error(`${file}: canonical must be an https://ailearnings.in/<path>/ URL ending in "/", got "${override}"`);
  }
  const target = path.join(SITE_ROOT, override.slice(SITE.length), 'index.html');
  if (!fs.existsSync(target)) {
    throw new Error(`${file}: canonical target ${override} has no page at ${path.relative(SITE_ROOT, target)}`);
  }
  return override;
}

module.exports = { SITE, frontmatterCanonical, resolveCanonical };
