const NO_RUN = /^<!--\s*no-run(?::\s*(.*?))?\s*-->\s*$/;

function splitFrontmatter(raw) {
  const m = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  return m ? { fm: m[1], body: m[2], bodyOffset: raw.slice(0, raw.length - m[2].length).split('\n').length - 1 } : { fm: null, body: raw, bodyOffset: 0 };
}

function parseFrontmatter(fm) {
  const meta = {};
  if (!fm) return meta;
  for (const line of fm.split('\n')) {
    const i = line.indexOf(':');
    if (i === -1) continue;
    const key = line.slice(0, i).trim();
    let val = line.slice(i + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) val = val.slice(1, -1);
    meta[key] = val;
  }
  return meta;
}

function extractCodeBlocks(body, lineOffset = 0) {
  const blocks = [];
  const lines = body.split('\n');
  let open = null;
  let pendingNoRun = null;
  lines.forEach((line, i) => {
    if (!open) {
      const marker = line.match(NO_RUN);
      if (marker) { pendingNoRun = marker[1] || 'no reason given'; return; }
      const fence = line.match(/^```(\S*)/);
      if (fence) {
        open = { lang: fence[1].toLowerCase(), start: i + 1 + lineOffset, code: [], skip: pendingNoRun };
        pendingNoRun = null;
      } else if (line.trim() !== '') {
        pendingNoRun = null;
      }
    } else if (/^```\s*$/.test(line)) {
      blocks.push({ lang: open.lang, line: open.start, code: open.code.join('\n'), skip: open.skip });
      open = null;
    } else {
      open.code.push(line);
    }
  });
  return { blocks, unclosed: open ? open.start : null };
}

function stripCode(body) {
  return body.replace(/```[\s\S]*?```/g, block => '\n'.repeat(block.split('\n').length - 1));
}

module.exports = { splitFrontmatter, parseFrontmatter, extractCodeBlocks, stripCode, NO_RUN };
