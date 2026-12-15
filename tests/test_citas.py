"""Citas de OpenAlex (respuestas simuladas, sin red)."""
import csv
import json
import os
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import citas  # noqa: E402
import resultados  # noqa: E402
from protoV3 import PaperRecord  # noqa: E402


citas.RETRY_WAIT = 0


def record(source, ident, title, doi=None, authors=("Ana Pérez",)):
    r = resultados.new_record(PaperRecord(source, ident, title, authors=list(authors), doi=doi))
    r.update(relevant=True)
    return r


def work(title, cited, doi=None, author="Ana Perez"):
    return {"id": f"https://openalex.org/W{cited}", "title": title, "cited_by_count": cited,
            "doi": doi and f"https://doi.org/{doi}", "publication_year": 2025,
            "authorships": [{"author": {"display_name": author}}]}


class FakeOpenAlex:
    def __init__(self, by_doi=(), by_title=(), status=200):
        self.by_doi, self.by_title, self.status = list(by_doi), list(by_title), status
        self.urls = []

    def __call__(self, url, headers=None):
        self.urls.append(url)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        kind, value = query["filter"][0].split(":", 1)
        if kind == "doi":
            wanted = value.lower().split("|")
            found = [w for w in self.by_doi
                     if w["doi"].lower().removeprefix("https://doi.org/") in wanted]
        else:
            found = self.by_title
        return self.status, {}, json.dumps({"results": found}).encode(), url


class Counts(unittest.TestCase):
    def count(self, records, web):
        with mock.patch.object(citas.pdfs, "http_get", web):
            return citas.count(records)

    def test_by_doi_and_by_arxiv_identifier(self):
        records = [record("ieee", "ieee_a", "First paper", doi="10.1109/A"),
                   record("arxiv", "2404.15159v3", "Second paper")]
        web = FakeOpenAlex(by_doi=[work("First paper", 7, "10.1109/a"),
                                   work("Second paper", 3, "10.48550/arxiv.2404.15159")])
        rows = self.count(records, web)
        self.assertEqual([(r["citas"], r["titulo"]) for r in rows],
                         [(7, "First paper"), (3, "Second paper")])

    def test_published_version_found_by_title_wins_if_it_has_more_citations(self):
        records = [record("arxiv", "2404.15159v3", "Mixture of LoRA & experts")]
        web = FakeOpenAlex(
            by_doi=[work("Mixture of LoRA & experts", 2, "10.48550/arxiv.2404.15159")],
            by_title=[work("Mixture of LoRA and Experts", 40),
                      work("Mixture of LoRA and experts", 99, author="John Smith"),
                      work("Something else", 500)])
        [row] = self.count(records, web)
        self.assertEqual(row["citas"], 40)

    def test_unknown_article_has_no_count_and_goes_last(self):
        records = [record("ieee", "ieee_x", "Nobody knows it", doi="10.1/x"),
                   record("ieee", "ieee_a", "Known", doi="10.1/a")]
        rows = self.count(records, FakeOpenAlex(by_doi=[work("Known", 0, "10.1/a")]))
        self.assertEqual([r["citas"] for r in rows], [0, ""])

    def test_service_error_stops_instead_of_writing_zeros(self):
        with self.assertRaises(citas.CitasError):
            self.count([record("ieee", "ieee_a", "T", doi="10.1/a")], FakeOpenAlex(status=429))


class DailyQuota(unittest.TestCase):
    def test_without_title_searches_the_doi_counts_are_kept_and_marked(self):
        doi_only = FakeOpenAlex(by_doi=[work("Second paper", 3, "10.48550/arxiv.2404.15159"),
                                        work("First paper", 7, "10.1109/a")])

        def web(url, headers=None):
            if "title.search" in url:
                return 429, {}, b"", url
            return doi_only(url, headers)

        records = [record("arxiv", "2404.15159v3", "Second paper"),
                   record("ieee", "ieee_a", "First paper", doi="10.1109/a"),
                   record("ieee", "ieee_b", "No doi record", doi="10.1/zz")]
        with mock.patch.object(citas.pdfs, "http_get", web):
            rows = citas.count(records)
        self.assertEqual([(r["citas"], r["titulo_comprobado"]) for r in rows],
                         [(7, "no hace falta"), (3, "no"), ("", "no")])

    def test_doi_queries_are_grouped_to_spend_few_credits(self):
        records = [record("ieee", f"i{n}", f"Paper {n}", doi=f"10.1/{n}") for n in range(192)]
        web = FakeOpenAlex(by_doi=[work(f"Paper {n}", n, f"10.1/{n}") for n in range(192)])
        with mock.patch.object(citas.pdfs, "http_get", web):
            citas.count(records)
        self.assertEqual(len(web.urls), 2)


class Retries(unittest.TestCase):
    def test_a_temporary_429_is_retried(self):
        web = FakeOpenAlex(by_doi=[work("Kept", 5, "10.1/a")])
        answers = iter([(429, {}, b"", "u")])

        def flaky(url, headers=None):
            return next(answers, None) or web(url, headers)

        with mock.patch.object(citas.pdfs, "http_get", flaky):
            [row] = citas.count([record("ieee", "ieee_a", "Kept", doi="10.1/a")])
        self.assertEqual(row["citas"], 5)


class Resume(unittest.TestCase):
    def test_checked_titles_are_not_searched_again_and_counts_are_kept(self):
        web = FakeOpenAlex()
        previous = {"2404.15159v3": {"citas": "40", "titulo_comprobado": "si",
                                     "openalex": "W40", "publicado_en": "ACL"}}
        with mock.patch.object(citas.pdfs, "http_get", web):
            [row] = citas.count([record("arxiv", "2404.15159v3", "Paper")], previous=previous)
        self.assertEqual((row["citas"], row["titulo_comprobado"], row["publicado_en"]),
                         (40, "si", "ACL"))
        self.assertFalse([u for u in web.urls if "title.search" in u])


class Command(unittest.TestCase):
    def test_writes_a_sorted_table_of_relevant_articles_once(self):
        data = Path(tempfile.mkdtemp(prefix="protoRag_citas_"))
        for name in ("2026-12-01_000000_a", "2026-12-02_000000_b"):
            run = data / "busquedas" / name
            run.mkdir(parents=True)
            rejected = record("ieee", "ieee_no", "Rejected", doi="10.1/no")
            rejected["relevant"] = False
            resultados.save_run(str(run), {"name": "x", "date": "d", "keywords": ["k"],
                                           "sources": ["ieee"]},
                                [record("ieee", "ieee_a", "Kept", doi="10.1/a"), rejected])
        web = FakeOpenAlex(by_doi=[work("Kept", 5, "10.1/a")])
        with mock.patch.object(citas.pdfs, "http_get", web):
            path = citas.run(data)
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        self.assertEqual([(r["citas"], r["titulo"], r["fuente"]) for r in rows],
                         [("5", "Kept", "IEEE")])


if __name__ == "__main__":
    unittest.main()
