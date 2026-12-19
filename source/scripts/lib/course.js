const fs = require('fs');
const path = require('path');
const { esc } = require('./byline');

const SAFE_URL = /^(\/[A-Za-z0-9\-_/#.]*|https:\/\/[^\s"<>]+)$/;

function url(u) {
  if (!SAFE_URL.test(u)) throw new Error(`course link is not a site path or https URL: ${u}`);
  return esc(u);
}

function slugOfPost(u) {
  const m = u.match(/^\/(?:blog|projects)\/(?:roadmap-guides\/)?([a-z0-9-]+)\/$/);
  return m ? m[1] : null;
}

function validate(course) {
  for (const key of ['headline', 'lead', 'glance', 'outcomes', 'modules', 'faq', 'whatYouGet', 'notIncluded', 'steps', 'projects', 'prerequisites', 'author']) {
    if (!course[key] || (Array.isArray(course[key]) && !course[key].length)) throw new Error(`course data is missing "${key}"`);
  }
  course.modules.forEach((m, i) => {
    for (const key of ['title', 'outcome', 'read', 'build', 'groups']) {
      if (!m[key] || (Array.isArray(m[key]) && !m[key].length)) throw new Error(`module ${i + 1} is missing "${key}"`);
    }
    m.groups.forEach((g, j) => {
      if (!g.title || !Array.isArray(g.items) || !g.items.length) throw new Error(`module ${i + 1} group ${j + 1} needs a title and items`);
    });
    if (m.n !== i + 1) throw new Error(`module numbers must run 1..n in order, got ${m.n} at position ${i + 1}`);
  });
}

function groups(list, pathSlug) {
  return (list || []).map(g => `<div class="c-group"><h4>${g.lessonSlug ? `<a href="/paths/${esc(pathSlug)}/${esc(g.lessonSlug)}/">${esc(g.title)}</a><span class="c-tag">Lesson</span>` : `${esc(g.title)}<span class="c-tag c-tag-plan">Lesson planned</span>`}</h4><ul>${g.items.map(i => `<li>${esc(i.t)}${i.planned ? '<span class="c-tag c-tag-plan">Planned</span>' : ''}</li>`).join('')}</ul></div>`).join('');
}

const lessons = m => m.groups.filter(g => g.lessonSlug).length;
const firstLesson = m => (m.groups.find(g => g.lessonSlug) || {}).lessonSlug;

function flow(steps) {
  if (!steps || !steps.length) return '';
  return `<ol class="c-flow" aria-label="How the pieces connect">${steps.map(s => `<li>${esc(s)}</li>`).join('')}</ol>`;
}

function renderCourse(course, { evidenceDir, pathSlug }) {
  if (!pathSlug) throw new Error('renderCourse needs pathSlug');
  validate(course);
  const verified = u => {
    const slug = slugOfPost(u);
    if (!slug) return false;
    const file = path.join(evidenceDir, `${slug}.json`);
    if (!fs.existsSync(file)) return false;
    const blocks = JSON.parse(fs.readFileSync(file, 'utf8')).code_blocks || {};
    return blocks.failed === 0 && blocks.executed > 0;
  };

  const moduleCards = course.modules.map(m => {
    const reads = m.read.map(r => `<li><a href="${url(r.url)}">${esc(r.title)}</a>${verified(r.url) ? '<span class="c-tag">Code run</span>' : ''}</li>`).join('');
    const build = m.build.url
      ? `<a href="${url(m.build.url)}">${esc(m.build.title)}</a>`
      : `${esc(m.build.text)} <span class="c-tag c-tag-plan">Planned</span>`;
    return `
      <article class="c-module" id="module-${m.n}">
        <div class="c-module-head">
          <span class="c-num">Module ${m.n}</span>
          ${lessons(m) ? `<span class="c-chip">${lessons(m)} of ${m.groups.length} sections have lessons</span>` : '<span class="c-chip c-chip-plan">Lessons planned</span>'}
          <span class="c-chip">${m.read.length} reference ${m.read.length === 1 ? 'post' : 'posts'}</span>
        </div>
        <h3>${esc(m.title)}</h3>
        <p class="c-outcome"><strong>After this you can</strong> ${esc(m.outcome)}</p>
        ${firstLesson(m) ? `<p class="c-lesson"><a href="/paths/${esc(pathSlug)}/${esc(firstLesson(m))}/">Start with the first lesson →</a></p>` : ''}
        <p class="c-build"><strong>Project:</strong> ${build}</p>
        ${flow(m.flow)}
        <div class="c-groups">${groups(m.groups, pathSlug)}</div>
        <div class="c-read"><h4>Read now</h4><ul>${reads}</ul></div>
      </article>`;
  }).join('');

  const outline = course.modules.map(m => `<li><span>${m.n}</span><a href="#module-${m.n}">${esc(m.title)}</a></li>`).join('');
  const glance = course.glance.map(([k, v]) => `<div class="c-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join('');
  const outcomes = course.outcomes.map((o, i) => `<li><span class="c-n">${i + 1}</span><span>${esc(o)}</span></li>`).join('');
  const steps = course.steps.map(([t, d]) => `<div class="c-step"><strong>${esc(t)}</strong><p>${esc(d)}</p></div>`).join('');
  const projects = course.projects.map(([name, u, skills, level]) => `<tr><td><a href="${url(u)}">${esc(name)}</a></td><td>${esc(skills)}</td><td>${esc(level)}</td></tr>`).join('');
  const faq = course.faq.map(([q, a]) => `<details class="c-faq"><summary>${esc(q)}</summary><p>${esc(a)}</p></details>`).join('');
  const first = course.modules[0].read[0].url;
  const get = course.whatYouGet.map(([t, d]) => `<div><strong>${esc(t)}</strong><p>${esc(d)}</p></div>`).join('');

  return `
<style>
  .course { display:grid; grid-template-columns:minmax(0,1fr) 20rem; gap:2.5rem; align-items:start; margin-top:1rem; }
  .course h2 { font-size:1.4rem; font-weight:700; color:#f9fafb; margin:2.5rem 0 0.5rem; }
  .course h2:first-child { margin-top:0; }
  .course .c-sub { color:#9ca3af; margin:0 0 1.25rem; }
  .course ul { list-style:none; padding:0; margin:0; }
  .course a { color:#818cf8; text-decoration:none; } .course a:hover { text-decoration:underline; }
  .c-side { position:sticky; top:1rem; background:rgba(31,41,55,0.5); border:1px solid rgba(255,255,255,0.1); border-radius:1rem; padding:1.5rem; }
  .c-side h2 { font-size:0.75rem; letter-spacing:0.08em; text-transform:uppercase; color:#9ca3af; margin:0 0 0.75rem; }
  .c-row { display:flex; justify-content:space-between; gap:1rem; padding:0.6rem 0; border-top:1px solid rgba(255,255,255,0.07); font-size:0.9rem; color:#9ca3af; }
  .c-row strong { color:#f3f4f6; text-align:right; font-weight:600; }
  .c-btn { display:block; text-align:center; margin-top:1.25rem; background:#6366f1; color:#fff !important; font-weight:600; padding:0.8rem 1rem; border-radius:0.6rem; }
  .c-btn:hover { background:#818cf8; text-decoration:none !important; }
  .c-outline { margin-top:1.25rem; padding-top:1rem; border-top:1px solid rgba(255,255,255,0.07); }
  .c-outline li { display:flex; gap:0.6rem; padding:0.3rem 0; font-size:0.9rem; }
  .c-outline li span { flex:none; width:1rem; color:#6b7280; }
  .c-outline ol { list-style:none; margin:0; padding:0; }
  .c-outcomes { display:grid; grid-template-columns:repeat(auto-fit,minmax(18rem,1fr)); gap:0.9rem 1.5rem; }
  .c-outcomes li { display:flex; gap:0.8rem; color:#d1d5db; line-height:1.5; }
  .c-n { flex:none; width:1.75rem; height:1.75rem; border-radius:0.5rem; background:rgba(99,102,241,0.18); color:#a5b4fc; font-weight:700; font-size:0.85rem; display:flex; align-items:center; justify-content:center; }
  .c-module { background:rgba(31,41,55,0.4); border:1px solid rgba(255,255,255,0.08); border-radius:1rem; padding:1.5rem; margin-bottom:1rem; scroll-margin-top:1rem; }
  .c-module-head { display:flex; flex-wrap:wrap; gap:0.5rem; align-items:center; margin-bottom:0.5rem; }
  .c-num { font-size:0.75rem; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#9ca3af; }
  .c-chip { font-size:0.7rem; font-weight:600; padding:0.2rem 0.6rem; border-radius:999px; background:rgba(16,185,129,0.12); color:#34d399; }
  .c-chip-plan { background:rgba(245,158,11,0.12); color:#fbbf24; }
  .c-module h3 { font-size:1.2rem; margin:0 0 0.5rem; color:#f9fafb; }
  .c-outcome { color:#d1d5db; margin:0 0 1rem; line-height:1.6; }
  .c-cols { display:grid; grid-template-columns:repeat(auto-fit,minmax(16rem,1fr)); gap:1.25rem; }
  .c-cols h4 { font-size:0.75rem; letter-spacing:0.06em; text-transform:uppercase; color:#9ca3af; margin:0 0 0.35rem; }
  .c-cols p { margin:0 0 0.9rem; color:#d1d5db; font-size:0.92rem; line-height:1.6; }
  .c-cols li { padding:0.2rem 0; font-size:0.92rem; }
  .c-lesson { margin:0 0 0.6rem; font-weight:600; }
  .c-build { margin:0 0 1rem; color:#d1d5db; }
  .c-flow { display:flex; flex-wrap:wrap; align-items:center; gap:0.4rem; list-style:none; padding:0.9rem; margin:0 0 1.1rem; background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2); border-radius:0.75rem; }
  .c-flow li { background:rgba(99,102,241,0.2); color:#e0e7ff; font-size:0.8rem; font-weight:600; padding:0.35rem 0.7rem; border-radius:0.45rem; }
  .c-flow li + li::before { content:"→"; color:#818cf8; margin-right:0.6rem; font-weight:700; }
  .c-groups { display:grid; grid-template-columns:repeat(auto-fit,minmax(15rem,1fr)); gap:1.1rem 1.5rem; margin-bottom:1rem; }
  .c-group h4, .c-read h4 { font-size:0.75rem; letter-spacing:0.06em; text-transform:uppercase; color:#9ca3af; margin:0 0 0.35rem; }
  .c-group li { position:relative; padding:0.15rem 0 0.15rem 1rem; font-size:0.9rem; color:#d1d5db; line-height:1.5; }
  .c-group li::before { content:""; position:absolute; left:0; top:0.65rem; width:0.35rem; height:0.35rem; border-radius:50%; background:#6366f1; }
  .c-read { border-top:1px solid rgba(255,255,255,0.07); padding-top:0.8rem; }
  .c-read li { padding:0.2rem 0; font-size:0.92rem; }
  .c-get { display:grid; grid-template-columns:repeat(auto-fit,minmax(14rem,1fr)); gap:1rem; }
  .c-get div { background:rgba(31,41,55,0.4); border:1px solid rgba(255,255,255,0.08); border-radius:0.9rem; padding:1rem 1.1rem; }
  .c-get strong { color:#f9fafb; } .c-get p { margin:0.3rem 0 0; color:#9ca3af; font-size:0.9rem; line-height:1.55; }
  .c-tag { margin-left:0.5rem; font-size:0.65rem; font-weight:700; padding:0.1rem 0.45rem; border-radius:999px; background:rgba(16,185,129,0.15); color:#34d399; white-space:nowrap; }
  .c-tag-plan { background:rgba(245,158,11,0.12); color:#fbbf24; }
  .c-steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(10rem,1fr)); gap:1rem; }
  .c-step { border-top:3px solid #6366f1; padding-top:0.7rem; } .c-step strong { color:#f9fafb; } .c-step p { margin:0.3rem 0 0; color:#9ca3af; font-size:0.9rem; line-height:1.5; }
  .c-table { width:100%; border-collapse:collapse; font-size:0.92rem; }
  .c-table th { text-align:left; color:#9ca3af; font-weight:600; padding:0.5rem 0.75rem; border-bottom:1px solid rgba(255,255,255,0.1); }
  .c-table td { padding:0.55rem 0.75rem; border-bottom:1px solid rgba(255,255,255,0.06); color:#d1d5db; }
  .c-faq { border-top:1px solid rgba(255,255,255,0.08); padding:0.9rem 0; }
  .c-faq summary { cursor:pointer; font-weight:600; color:#f3f4f6; }
  .c-faq p { margin:0.6rem 0 0; color:#9ca3af; line-height:1.65; }
  .c-author { margin-top:2rem; display:flex; gap:1rem; align-items:center; background:rgba(31,41,55,0.4); border:1px solid rgba(255,255,255,0.08); border-radius:1rem; padding:1.25rem 1.5rem; }
  .c-avatar { flex:none; width:3.25rem; height:3.25rem; border-radius:50%; background:#4f46e5; color:#fff; font-weight:700; display:flex; align-items:center; justify-content:center; }
  .c-author p { margin:0.25rem 0 0; color:#9ca3af; font-size:0.9rem; }
  @media (max-width: 60rem) { .course { grid-template-columns:minmax(0,1fr); } .c-side { position:static; order:-1; } }
</style>
<div class="course">
  <div>
    <h2>What you will be able to do</h2>
    <p class="c-sub">One skill per module, each ending with something you build.</p>
    <ul class="c-outcomes">${outcomes}</ul>

    <h2>Prerequisites</h2>
    <p class="c-sub">${esc(course.prerequisites)}</p>

    <h2 id="outline">Course outline</h2>
    <p class="c-sub">Take the modules in order, or jump to the one you need. Each lists the reference posts that exist today and the lesson that is planned.</p>
    ${moduleCards}

    <h2>How every module works</h2>
    <div class="c-steps">${steps}</div>

    <h2>What you get</h2>
    <div class="c-get">${get}</div>
    <p class="c-sub" style="margin-top:1rem">${esc(course.notIncluded)}</p>

    <h2>Projects, in order</h2>
    <table class="c-table"><thead><tr><th>Project</th><th>Skills</th><th>Level</th></tr></thead><tbody>${projects}</tbody></table>

    <h2>${esc(course.instructorsTitle || 'Who writes it')}</h2>
    <div class="c-author" style="margin-top:0">
      <div class="c-avatar">${esc(course.author.name[0])}</div>
      <div><strong><a href="/about/">${esc(course.author.name)}</a></strong><p>${esc(course.author.title)}. ${esc(course.author.text.replace(/ See how we make lessons\.$/, ''))} <a href="/about/#how">How we make lessons</a></p></div>
    </div>

    <h2>Questions</h2>
    ${faq}
  </div>
  <aside class="c-side">
    <h2>Path at a glance</h2>
    ${glance}
    <a class="c-btn" href="${url(first)}">Start with module 1</a>
    <nav class="c-outline" aria-label="Modules"><h2>Modules</h2><ol>${outline}</ol></nav>
  </aside>
</div>`;
}

function courseSchema(course, canonical) {
  return {
    '@context': 'https://schema.org',
    '@type': 'Course',
    name: course.headline,
    description: course.lead,
    url: canonical,
    isAccessibleForFree: true,
    provider: { '@type': 'Organization', name: 'AI Learning Hub', url: 'https://ailearnings.in/' },
  };
}

function faqSchema(course) {
  return {
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    mainEntity: course.faq.map(([q, a]) => ({ '@type': 'Question', name: q, acceptedAnswer: { '@type': 'Answer', text: a } })),
  };
}

module.exports = { renderCourse, courseSchema, faqSchema, validate, slugOfPost };
