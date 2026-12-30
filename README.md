# PSyKE documentation site

GitHub Pages serves this branch directly. Preview with `python -m http.server 8000 --bind 127.0.0.1` from its root. The CSS, JavaScript and licensed fonts are local. No build step is needed.

Run `python iris_rules.py` in the quickstart environment to reproduce the seven demo rules, examples and test scores. The four-feature demo uses its own extraction settings. Keep the script, the snippets and tables in `index.html` and the intervals and Iris rows in `app.js` in sync. Check each rule button, reset, both disagreement rows and the exact boundary values for all five splits. The lower bound is open and the upper bound is closed.

The library reads the versioned publications.json snapshot on this branch. The monthly workflow proposes additions via pull requests. Check titles, evidence and links before merging. See [crawler instructions](https://github.com/psykei/psyke-python/blob/4cc1b9a3fbf171ec000ef3c4e256257edbd54b7c/tools/README.md).
