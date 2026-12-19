const esc = s => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const DEFAULT_BIO = 'Mamta Chauhan writes and edits the lessons on ailearnings.in, a free learning site for developers who want to build with AI.';

function initialOf(authorName) {
  return (authorName.trim()[0] || '?').toUpperCase();
}

function aiNote({ meta, authorName, formatDate }) {
  let note = 'Drafted with AI assistance.';
  const reviewedOn = meta.reviewedOn || meta.reviewed_on;
  if (reviewedOn) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(reviewedOn)) throw new Error(`reviewedOn must be YYYY-MM-DD, got "${reviewedOn}"`);
    note += ` Reviewed by ${esc(meta.reviewedBy || meta.reviewed_by || authorName)} on ${formatDate(reviewedOn)}.`;
  }
  return `${note} <a href="/about/#how">How we make lessons</a>`;
}

module.exports = { DEFAULT_BIO, initialOf, aiNote, esc };
