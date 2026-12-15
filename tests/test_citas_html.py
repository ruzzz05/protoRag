import csv
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import citas_html  # noqa: E402

COLUMNS = ["citas", "año", "fuente", "titulo", "doi", "publicado_en", "titulo_comprobado", "openalex", "id"]


def row(citas, title, source="arXiv", openalex="W1", doi="", ident="2404.15159v1"):
    return dict(zip(COLUMNS, [citas, "2025", source, title, doi, "ACL", "si", openalex, ident]))


class Page(unittest.TestCase):
    def data(self, html):
        return json.loads(re.search(r"const D = (\[.*?\]);\n", html, re.S).group(1))

    def test_every_article_with_a_count_is_in_the_page(self):
        html = citas_html.build_html([row("7", "A"), row("0", "B"), row("", "Sin ficha")])
        self.assertEqual([r["t"] for r in self.data(html)], ["A", "B"])
        self.assertEqual(self.data(html)[1]["c"], 0)

    def test_preprints_are_the_ones_without_a_venue_other_than_arxiv(self):
        def made(venue):
            r = row("1", "A")
            r["publicado_en"] = venue
            return r
        html = citas_html.build_html([made("arXiv"), made(""), made("arXiv.org"), made("ACL")])
        self.assertEqual([r["p"] for r in self.data(html)], [True, True, True, False])

    def test_manual_figures_are_marked(self):
        html = citas_html.build_html([row("3", "A", openalex="Semantic Scholar")])
        self.assertEqual(self.data(html)[0]["k"], "Semantic Scholar")

    def test_a_title_cannot_close_the_script_tag(self):
        html = citas_html.build_html([row("1", "</script><b>x</b>")])
        self.assertEqual(html.count("</script>"), 1)
        self.assertEqual(self.data(html)[0]["t"], "</script><b>x</b>")

    def test_file_is_written_next_to_the_csv(self):
        folder = Path(tempfile.mkdtemp(prefix="protoRag_html_"))
        with open(folder / "citas.csv", "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter=";")
            writer.writeheader()
            writer.writerow(row("5", "Kept"))
        path = citas_html.write_html(folder / "citas.csv")
        self.assertEqual(path, folder / "citas.html")
        self.assertIn("Kept", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
