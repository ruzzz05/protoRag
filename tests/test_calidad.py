"""Filtro de calidad (JCR e ICORE) y panel único, sin red."""
import csv
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calidad  # noqa: E402
import panel  # noqa: E402

JCR = {
    "0957-4174": {"revista_jcr": "EXPERT SYSTEMS WITH APPLICATIONS", "cuartil": "Q1"},
    "1234-5678": {"revista_jcr": "Slow Journal", "cuartil": "Q3"},
    "2998-4157": {"revista_jcr": "IEEE Transactions on Networking", "cuartil": "N/A"},
    calidad.name_key("Information Processing & Management"):
        {"revista_jcr": "INFORMATION PROCESSING & MANAGEMENT", "cuartil": "Q1"},
}
ICORE = {"ICLR": ("A*", "International Conference on Learning Representations"),
         "IJCNN": ("B", "IEEE International Joint Conference on Neural Networks"),
         "ICASSP": ("Multiconference", "IEEE ICASSP")}


def row(venue, title="T", citas="5"):
    return {"publicado_en": venue, "titulo": title, "citas": citas, "doi": "10.1/x", "id": "1"}


class Classify(unittest.TestCase):
    def go(self, venue, kind, issn=""):
        return calidad.classify(row(venue), kind, issn, JCR, ICORE)

    def test_journals_pass_with_q1_or_q2_only(self):
        self.assertEqual(self.go("Expert Systems", "journal", "0957-4174")["decision"], "pasa")
        low = self.go("Slow Journal", "journal", "1234-5678")
        self.assertEqual((low["decision"], low["jcr"]), ("no pasa", "Q3"))

    def test_journal_found_by_name_when_the_issn_differs(self):
        found = self.go("Information Processing & Management", "journal", "0020-0271")
        self.assertEqual((found["decision"], found["jcr"]), ("pasa", "Q1"))

    def test_journals_without_quartile_or_jcr_are_left_to_review(self):
        self.assertIn("sin cuartil", self.go("IEEE Transactions on Networking", "journal", "2998-4157")["motivo"])
        self.assertIn("no figura", self.go("Unknown Journal", "journal", "9999-9999")["motivo"])
        self.assertEqual(self.go("Unknown Journal", "journal")["decision"], "revisar")

    def test_conferences_by_icore_rank(self):
        top = self.go("International Conference on Learning Representations", "conference")
        self.assertEqual((top["decision"], top["icore"]), ("pasa", "A*"))
        self.assertEqual(self.go("IEEE Joint Conference on Neural Networks (IJCNN)", "conference")["decision"], "no pasa")
        self.assertEqual(self.go("IEEE Int. Conference on Acoustics, Speech and Signal", "conference")["decision"], "revisar")
        self.assertIn("no está en ICORE", self.go("Some Local Congress", "conference")["motivo"])

    def test_scimago_decides_journals_that_jcr_lacks(self):
        scimago = {"28358856": ("Transactions on Machine Learning Research", "journal", "Q2"),
                   "11112222": ("Quartile-less Journal", "journal", "-")}
        out = calidad.classify(row("TMLR"), "journal", "2835-8856", JCR, ICORE, scimago)
        self.assertEqual((out["decision"], out["scimago"], out["jcr"]), ("pasa", "Q2", ""))
        none = calidad.classify(row("Q"), "journal", "1111-2222", JCR, ICORE, scimago)
        self.assertEqual(none["decision"], "revisar")
        self.assertIn("sin cuartil", none["motivo"])

    def test_scimago_does_not_override_icore_and_proceedings_have_no_quartile(self):
        scimago = {calidad.name_key("Some Local Congress"): ("Some Local Congress", "conference and proceedings", "-")}
        out = calidad.classify(row("Some Local Congress"), "conference", "", JCR, ICORE, scimago)
        self.assertEqual(out["decision"], "revisar")
        self.assertIn("sin cuartil", out["motivo"])
        top = calidad.classify(row("International Conference on Learning Representations"), "conference",
                               "", JCR, ICORE, scimago)
        self.assertEqual(top["decision"], "pasa")

    def test_book_series_cannot_be_decided(self):
        out = self.go("Lecture notes in computer science", "book series")
        self.assertEqual(out["decision"], "revisar")

    def test_unknown_source_with_a_known_conference_name_counts_as_conference(self):
        out = calidad.classify(row("International Conference on Learning Representations"), "sin dato", "",
                               JCR, ICORE)
        self.assertEqual((out["decision"], out["icore"]), ("pasa", "A*"))


class Files(unittest.TestCase):
    def test_loads_icore_export_and_jcr_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            icore = Path(tmp) / "icore.csv"
            icore.write_text('1,International Conference on Learning Representations,ICLR,ICORE2026,A*,Yes,4602,,\n',
                             encoding="utf-8")
            jcr = Path(tmp) / "jcr.csv"
            with open(jcr, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["revista_jcr", "issn", "eissn", "cuartil"])
                w.writerow(["Neural Networks", "0893-6080", "1879-2782", "Q1"])
                w.writerow(["New Journal", "N/A", "2998-4157", "N/A"])
            self.assertEqual(calidad.load_icore(icore)["ICLR"][0], "A*")
            table = calidad.load_jcr(jcr)
            self.assertEqual(table["1879-2782"]["cuartil"], "Q1")
            self.assertNotIn("N/A", table)
            self.assertIn(calidad.name_key("NEURAL NETWORKS"), table)

    def test_loads_scimago_with_issn_without_hyphen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scimagojr 2025.csv"
            path.write_text('Rank;Sourceid;Title;Type;Issn;SJR Best Quartile\n'
                            '1;1;"Foo Journal";journal;"15424863, 00079235";Q1\n', encoding="utf-8-sig")
            table = calidad.load_scimago(path)
            self.assertEqual(table["00079235"][2], "Q1")
            self.assertEqual(table[calidad.name_key("Foo Journal")][1], "journal")


class Panel(unittest.TestCase):
    ROWS = [{"decision": "pasa", "motivo": "revista JCR Q1", "jcr": "Q1", "scimago": "", "icore": "", "citas": "3",
             "titulo": "A </script> title", "publicado_en": "Neural Networks", "doi": "10.1/x"}]

    def test_quality_page_keeps_titles_from_closing_the_script(self):
        page = panel.build_calidad(self.ROWS)
        self.assertNotIn("A </script> title", page)
        data = json.loads(re.search(r"const D = (\[.*?\]);\nconst state", page, re.S)[1])
        self.assertEqual(data[0]["titulo"], "A </script> title")

    def test_panel_has_three_tabs_and_a_relative_map_path(self):
        page = panel.build_panel("<html>citas</html>", self.ROWS, "../protoRag/index/mapa.html")
        for tab in ('data-t="citas"', 'data-t="calidad"', 'data-t="mapa"'):
            self.assertIn(tab, page)
        self.assertIn('data-src="../protoRag/index/mapa.html"', page)
        self.assertIn("&lt;html&gt;citas", page)


if __name__ == "__main__":
    unittest.main()
