(() => {
  const section = document.getElementById('publications');
  const search = section.querySelector('input');
  const filter = section.querySelector('select');
  const status = section.querySelector('[role=status]');
  const list = section.querySelector('ol');
  const more = section.querySelector('button');
  const labels = {
    use: 'Application',
    extension: 'Extension',
    core: 'Platform',
    cite: 'Citation'
  };
  const normalize = (s) => s.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
  const element = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };
  function link(url, label) {
    const anchor = element('a', label);
    if (/^https:\/\//i.test(url)) anchor.href = url;
    return anchor;
  }
  function entry(paper) {
    const item = document.createElement('li');
    const title = document.createElement('h3');
    const doi = paper.doi && 'https://doi.org/' + paper.doi;
    title.append(link(doi || paper.url, paper.title));
    const details = document.createElement('details');
    details.append(element('summary', 'Evidence and links'), element('p', paper.evidence));
    details.append(link(paper.url, 'Source ↗'));
    if (paper.cited) details.append(link(paper.cited, 'Cited work ↗'));
    if (doi && paper.url.toLowerCase() !== doi.toLowerCase()) details.append(link(doi, 'DOI ↗'));
    item.append(
      element('small', paper.year + ' / ' + labels[paper.relation]),
      title,
      element('p', paper.authors.join(', ')),
      details
    );
    return item;
  }
  async function load() {
    const response = await fetch('publications.json');
    if (!response.ok) throw new Error('Missing publication index');
    const { papers, updated } = await response.json();
    const order = Object.keys(labels);
    papers.sort(
      (a, b) =>
        order.indexOf(a.relation) - order.indexOf(b.relation) ||
        b.year - a.year ||
        a.title.localeCompare(b.title, 'en')
    );
    for (const option of filter.options) {
      const count = papers.filter((p) => !option.value || option.value === p.relation).length;
      option.textContent += ' (' + count + ')';
    }
    const batch = 5;
    let matches;
    function page() {
      const start = list.children.length;
      const next = matches.slice(start, start + batch).map(entry);
      list.append(...next);
      more.hidden = list.children.length >= matches.length;
      status.textContent = matches.length
        ? 'Showing ' + list.children.length + ' of ' + matches.length + ' · Updated ' + updated
        : 'No matches. Try a different author or category.';
      if (start > 0) next[0].querySelector('a').focus();
    }
    function refresh() {
      const terms = normalize(search.value).trim().split(/\s+/);
      matches = papers.filter((p) => {
        if (filter.value && p.relation !== filter.value) return false;
        const text = normalize([p.title, ...p.authors, p.year, p.doi].join(' '));
        return terms.every((t) => text.includes(t));
      });
      list.replaceChildren();
      page();
    }
    search.addEventListener('input', refresh);
    filter.addEventListener('change', refresh);
    more.addEventListener('click', page);
    refresh();
    section.querySelector('.library-tools').hidden = false;
  }
  load().catch(() => {
    status.textContent = 'The index could not load. Open the saved JSON or the research guide.';
  });
})();
