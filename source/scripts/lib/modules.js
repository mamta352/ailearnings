const { esc } = require('./byline');

function moduleRefs(course, slug) {
  for (const [moduleIndex, module] of course.modules.entries()) {
    const groupIndex = module.groups.findIndex(g => g.lessonSlug === slug);
    if (groupIndex !== -1) {
      return { moduleIndex, module, groupIndex, group: module.groups[groupIndex], total: course.modules.length };
    }
  }
  throw new Error(`no section in the course data has lessonSlug "${slug}"`);
}

function sectionLabel({ moduleIndex, module, groupIndex, group, total }) {
  return `Module ${moduleIndex + 1} of ${total} · Section ${groupIndex + 1} of ${module.groups.length}: ${group.title}`;
}

function lessonHref(pathSlug, slug) {
  return `/paths/${esc(pathSlug)}/${esc(slug)}/`;
}

function link(href, text) {
  return `<a href="${href}" class="text-blue-400 hover:text-blue-300">${text}</a>`;
}

function sectionTarget(pathSlug, group) {
  return group.lessonSlug
    ? link(lessonHref(pathSlug, group.lessonSlug), esc(group.title))
    : `${esc(group.title)} <span class="text-gray-500">(lesson planned)</span>`;
}

function neighbours(course, ref, pathSlug) {
  const { moduleIndex, module, groupIndex } = ref;
  const prevGroup = module.groups[groupIndex - 1];
  const nextGroup = module.groups[groupIndex + 1];
  const nextModule = course.modules[moduleIndex + 1];
  let next = null;
  if (nextGroup) next = `<strong>Next section:</strong> ${sectionTarget(pathSlug, nextGroup)}`;
  else if (nextModule) {
    const first = nextModule.groups.find(g => g.lessonSlug);
    next = first
      ? `<strong>Next module:</strong> ${link(lessonHref(pathSlug, first.lessonSlug), esc(nextModule.title))}`
      : `<strong>Next module:</strong> ${link(`/paths/${esc(pathSlug)}/#module-${nextModule.n}`, esc(nextModule.title))} <span class="text-gray-500">(lesson planned)</span>`;
  }
  const prev = prevGroup ? `<strong>Previous section:</strong> ${sectionTarget(pathSlug, prevGroup)}` : null;
  return { prev, next: next || 'This is the last module.' };
}

function lessonNavHtml(course, ref, pathSlug) {
  const { module, group } = ref;
  const items = module.groups.map(g => {
    const label = esc(g.title);
    if (g === group) return `<li class="text-white font-semibold">${label} <span class="text-gray-500 font-normal">(you are here)</span></li>`;
    return `<li>${g.lessonSlug ? link(lessonHref(pathSlug, g.lessonSlug), label) : `${label} <span class="text-gray-500">(planned)</span>`}</li>`;
  }).join('');
  const { prev, next } = neighbours(course, ref, pathSlug);
  const rows = [prev, next].filter(Boolean).map(r => `<p class="text-sm text-gray-300 mb-2">${r}</p>`).join('');
  return `<nav aria-label="Sections in this module" class="mb-6"><p class="text-xs font-semibold tracking-wider text-gray-500 mb-2" style="text-transform:uppercase;">In this module</p><ol class="text-sm text-gray-300 mb-4" style="list-style:decimal;padding-left:1.25rem;">${items}</ol>${rows}</nav>\n      `;
}

module.exports = { moduleRefs, sectionLabel, lessonNavHtml };
