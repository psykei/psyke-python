"""Offline regression tests for the two project bibliographies."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from tools import publications as pubs


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "publications.json"
        self.row = dict(
            title="Some paper",
            year=2023,
            authors=["A. Researcher"],
            doi="10.1234/abc",
            url="https://example.org/article",
            relation="use",
            evidence="Use in section 2",
        )
        self.before = json.dumps(
            dict(project="psyki", papers=[self.row], updated="2023-01-01")
        )
        self.path.write_text(self.before, encoding="utf-8")
        self.new = dict(self.row, title="Another work", doi="10.1234/bcd")

    def test_equal_or_smaller_retains_the_original_bytes(self):
        for result in (
            [],
            [dict(self.row, title="Other spelling", doi="https://doi.org/10.1234/ABC")],
            [dict(self.row, title="Some PAPER!", doi="")],
        ):

            def fetch(project, catalog):
                for item in result:
                    catalog.add(item)
                return 1

            self.assertFalse(pubs.update("psyki", self.path, fetch))
            self.assertEqual(self.before, self.path.read_text(encoding="utf-8"))

    def test_reviewed_exclusions_are_not_proposed_again(self):
        old = json.loads(self.before)
        old["excluded"] = [
            dict(title="Other Work!", doi="10.1234/BCD", reason="Wrong reference")
        ]
        self.path.write_text(json.dumps(old), encoding="utf-8")

        def fetch(project, catalog):
            self.assertFalse(catalog.add(self.new))
            self.assertFalse(catalog.add(dict(self.new, title="other work", doi="")))
            self.assertTrue(catalog.add(dict(self.new, title="New title", doi="")))
            return 1

        self.assertTrue(pubs.update("psyki", self.path, fetch))
        updated = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(updated["excluded"], old["excluded"])
        self.assertEqual(len(updated["papers"]), 2)

    def test_atomic_union_keeps_manual_use_and_older_entries(self):
        def fetch(project, catalog):
            catalog.add(dict(self.row, relation="cite"))
            catalog.add(self.new)
            return 1

        self.assertTrue(pubs.update("psyki", self.path, fetch))
        self.assertEqual(
            json.loads(self.path.read_text(encoding="utf-8"))["papers"],
            [self.row, self.new],
        )
        self.assertFalse(pubs.update("psyki", self.path, fetch))

    def test_incomplete_page_and_network_outage_do_not_change_backup(self):
        def partial(*_args):
            yield self.new.copy()
            raise URLError("unavailable")

        with (
            patch.object(pubs, "openalex", partial),
            patch.object(pubs, "scholar", partial),
            patch.object(pubs, "opencitations", partial),
        ):
            self.assertFalse(pubs.update("psyki", self.path))
        self.assertEqual(self.before, self.path.read_text(encoding="utf-8"))

    def test_rejects_mismatched_project_and_invalid_links(self):
        with self.assertRaises(ValueError):
            pubs.update("psyke", self.path)
        with self.assertRaises(ValueError):
            pubs.Catalog([dict(self.row, url="javascript:alert(0)")])
        self.assertEqual(self.before, self.path.read_text(encoding="utf-8"))

    def test_openalex_follows_cursors_and_includes_conferences(self):
        work = dict(
            title="Proceedings paper",
            type="conference-paper",
            is_retracted=False,
            id="https://openalex.org/W123",
            publication_year=2022,
            authorships=[{"author": {"display_name": "A. Writer"}}],
        )
        with patch.object(
            pubs,
            "get",
            side_effect=[
                {
                    "results": [dict(work, is_retracted=True)],
                    "meta": {"next_cursor": "next"},
                },
                {"results": [work], "meta": {"next_cursor": None}},
            ],
        ) as api:
            records = list(pubs.openalex(pubs.SEEDS["psyke"][0]))
        self.assertEqual(api.call_args.kwargs["cursor"], "next")
        self.assertEqual([r["title"] for r in records], ["Proceedings paper"])

    def test_invalid_page_does_not_replace_valid_backup(self):
        with patch.object(pubs, "get", return_value={"error": "quota"}):
            self.assertFalse(pubs.update("psyki", self.path))
        self.assertEqual(self.before, self.path.read_text(encoding="utf-8"))
