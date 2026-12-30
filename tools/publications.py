"""Grow a PSyKI or PSyKE Pages snapshot using incoming citation edges."""

import argparse
import datetime
from http.client import HTTPException
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

# The DOI-less WOA article has different identifiers in the two indexes.
# Keep the referenced work visible, particularly for citations to extensions.
SEEDS = {
    "psyki": [
        ("W4297897134", "10.1007/978-3-031-15565-9_6", "PSyKI design"),
        ("W4381996778", "10.1007/s10458-023-09609-6", "PSyKI quality of service"),
    ],
    "psyke": [
        ("W3204048750", "24d6ee78d957192d38793b97326f9cfc4cfd73d9", "PSyKE design"),
        ("W4284967716", "10.3233/IA-210120", "PSyKE platform and experiments"),
        ("W4323903890", "10.1007/978-3-031-27181-6_1", "PSyKE technology"),
        ("W4297897402", "10.1007/978-3-031-15565-9_8", "PSyKE Semantic Web extension"),
    ],
}


def get(url, **params):
    if params:
        url += "?" + urlencode(params)
    request = Request(
        url,
        headers={"User-Agent": "PSyKEI-bibliography/1.0 (+https://github.com/psykei)"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def doi_value(raw):
    return (
        re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw or "", flags=re.I)
        .strip()
        .lower()
    )


def key(title):
    title = unicodedata.normalize("NFKD", title).casefold()
    return "".join(char for char in title if char.isalnum())


def paper(title, year, authors, doi, url):
    doi = doi_value(doi)
    if not title or not year or not authors or not key(title):
        return None
    if doi:
        url = "https://doi.org/" + quote(doi, safe="/():;._-")
    return dict(
        title=" ".join(title.split()),
        year=int(year),
        authors=authors,
        doi=doi,
        url=url,
        relation="cite",
    )


def openalex(seed):
    cursor = "*"
    seen = set()
    while cursor:
        if cursor in seen:
            raise ValueError("Repeated OpenAlex cursor")
        seen.add(cursor)
        page = get(
            "https://api.openalex.org/works",
            filter="cites:" + seed[0],
            select="id,title,doi,publication_year,authorships,type,is_retracted",
            per_page=100,
            cursor=cursor,
        )
        for work in page["results"]:
            if work["is_retracted"] or work["type"] not in {
                "article",
                "preprint",
                "book-chapter",
                "conference-paper",
                "software-paper",
                "review",
                "proceedings-article",
            }:
                continue
            authors = [
                a["author"]["display_name"]
                for a in work["authorships"]
                if a["author"]["display_name"]
            ]
            yield paper(
                work["title"],
                work["publication_year"],
                authors,
                work.get("doi"),
                work["id"],
            )
        cursor = page["meta"].get("next_cursor")


def scholar(seed):
    ident = ("DOI:" if "/" in seed[1] else "") + seed[1]
    url = f"https://api.semanticscholar.org/graph/v1/paper/{ident}/citations"
    offset = 0
    while True:
        page = get(
            url,
            fields="title,year,authors,externalIds,publicationTypes",
            limit=100,
            offset=offset,
        )
        for edge in page["data"]:
            work = edge["citingPaper"]
            if not work or not work.get("paperId"):
                continue
            if {"Dataset", "Book", "Dissertation"}.intersection(
                work.get("publicationTypes") or []
            ):
                continue
            authors = [a["name"] for a in work["authors"] if a.get("name")]
            yield paper(
                work["title"],
                work["year"],
                authors,
                (work.get("externalIds") or {}).get("DOI"),
                "https://www.semanticscholar.org/paper/" + work["paperId"],
            )
        if "next" not in page:
            break
        if page["next"] <= offset:
            raise ValueError("Invalid Semantic Scholar pagination")
        offset = page["next"]


def opencitations(seed, known):
    """Fill DOI gaps with Crossref metadata. Skip DOI-less seed papers."""
    if "/" not in seed[1]:
        return
    edges = get("https://api.opencitations.net/index/v2/citations/doi:" + seed[1])
    for edge in edges:
        match = re.search(r"\bdoi:(\S+)", edge["citing"])
        if not match or match[1].lower() in known:
            continue
        work = get("https://api.crossref.org/works/" + quote(match[1], safe="/"))[
            "message"
        ]
        if work["type"] not in {
            "journal-article",
            "proceedings-article",
            "book-chapter",
            "posted-content",
        }:
            continue
        authors = [
            " ".join(filter(None, (a.get("given"), a.get("family") or a.get("name"))))
            for a in work.get("author", [])
        ]
        yield paper(
            work["title"][0],
            work["published"]["date-parts"][0][0],
            authors,
            work["DOI"],
            work["URL"],
        )


def validate(record):
    url = urlsplit(record["url"])
    if (
        url.scheme != "https"
        or not isinstance(record["authors"], list)
        or not record["evidence"].strip()
        or not url.netloc
        or not key(record["title"])
        or not isinstance(record["year"], int)
        or not record["authors"]
        or not all(isinstance(a, str) and a.strip() for a in record["authors"])
        or record["relation"] not in {"core", "use", "extension", "cite"}
    ):
        raise ValueError(f"Invalid record {record.get('title')!r}")


class Catalog:
    def __init__(self, papers, excluded=()):
        self.items, self.dois, self.titles = [], set(), set()
        for entry in excluded:
            if not entry["reason"].strip() or not key(entry["title"]):
                raise ValueError("An exclusion needs a title and a reason")
            self.titles.add(key(entry["title"]))
            doi = doi_value(entry.get("doi"))
            if doi:
                self.dois.add(doi)
        for row in papers:
            if not self.add(row):
                raise ValueError("Duplicate record in snapshot: " + row["title"])

    def add(self, row):
        validate(row)
        doi, title = doi_value(row.get("doi")), key(row["title"])
        if (doi and doi in self.dois) or title in self.titles:
            return False
        self.titles.add(title)
        if doi:
            self.dois.add(doi)
        self.items.append(row)
        return True


def crawl(project, catalog):
    complete = 0
    for seed in SEEDS[project]:
        for service, fetch in (
            ("OpenAlex", openalex),
            ("Semantic Scholar", scholar),
            ("OpenCitations", lambda s: opencitations(s, catalog.dois)),
        ):
            if service == "OpenCitations" and "/" not in seed[1]:
                continue
            try:
                # Read and validate all pages before accepting this source.
                found = [row for row in fetch(seed) if row]
                for row in found:
                    row.update(
                        evidence=f"{service} indexes a citation to {seed[2]}.",
                        cited="https://openalex.org/" + seed[0],
                    )
                    validate(row)
            except (
                HTTPException,
                URLError,
                OSError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
            ) as exc:
                print(f"{seed[0]} {service} unavailable: {exc}", file=sys.stderr)
                continue
            complete += 1
            added = 0
            for row in found:
                added += catalog.add(row)
            print(f"{seed[0]} {service}: {len(found)} records, {added} new", flush=True)
    return complete


def update(project, path, fetch=crawl):
    original = json.loads(path.read_text(encoding="utf-8"))
    if original["project"] != project:
        raise ValueError("Project and snapshot do not match")
    catalog = Catalog(original["papers"], original.get("excluded", []))
    before = len(catalog.items)
    complete = fetch(project, catalog)
    if not complete or len(catalog.items) <= before:
        print(f"Keeping the {before}-paper snapshot")
        return False
    snapshot = dict(
        original, papers=catalog.items, updated=datetime.date.today().isoformat()
    )
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as handle:
        json.dump(snapshot, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    try:
        os.chmod(handle.name, 0o644)
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)
    print(f"Updated {project} from {before} to {len(catalog.items)} papers")
    return True


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", choices=SEEDS)
    cli.add_argument("snapshot", type=Path)
    options = cli.parse_args()
    update(options.project, options.snapshot)
