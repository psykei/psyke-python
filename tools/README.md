# Publication index

The PSyKE and PSyKI sites each serve their own `publications.json` from the root of their `gh-pages` branch. This versioned snapshot is the public index and the last known good backup. Page views never contact the bibliographic APIs.

Run the shared Python 3.11+ script from this checkout. For example, with the two Pages checkouts alongside it, use

```bash
python tools/publications.py psyke ../psyke-pages/publications.json
python tools/publications.py psyki ../psyki-pages/publications.json
python -m unittest discover -s test/unit -p 'test_publications.py'
```

The `SEEDS` table lists the platform papers and selected extensions. The script follows incoming citations with [OpenAlex](https://developers.openalex.org/) and [Semantic Scholar](https://api.semanticscholar.org/), supplementing DOI records with [OpenCitations](https://api.opencitations.net/index/v2) and [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/). Discovery is limited by the indexes, missing references and rate limits. An indexed citation to an extension may concern the research method alone.

Each source and seed is read independently. If a page fails, that incomplete result is discarded. Other complete sources can still add papers. Existing entries take priority over normalized DOI or title matches. The crawler never removes a record and only replaces the file atomically if the unique count grows. Empty responses, outages and runs without additions leave the previous file unchanged. Git history retains older snapshots.

The monthly workflow also supports manual dispatch. It opens a PR against `gh-pages` when new records are found. Check alternate titles, preprints, metadata errors and possible omissions before merging. Add missing papers directly to the snapshot in a PR. Provide a bibliographic URL and evidence for each paper. Use `core` for platform descriptions, `extension` for new capabilities, `use` for explicit software applications and `cite` for citations. Include a section or page when assigning a verified use. The automated collector assigns only `cite`.

For a rejected match, add its title, DOI if available and a reason to the optional top-level `excluded` list in the snapshot. Each object has `title`, `doi` and `reason` fields. The crawler skips normalized title or DOI matches until the entry is removed in review. Recheck provisional exclusions when better metadata becomes available.
