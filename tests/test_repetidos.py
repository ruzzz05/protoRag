import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import registro  # noqa: E402
import resultados  # noqa: E402
import zotero_local  # noqa: E402


class AmpersandAndAnd(unittest.TestCase):
    def test_both_spellings_are_the_same_article(self):
        for keys in (registro.aliases, zotero_local._match_keys):
            with self.subTest(keys=keys.__name__):
                self.assertTrue(set(keys("", "Search & Rank")) & set(keys("", "Search and Rank")))

    def test_articles_registered_before_the_change_are_still_found(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = registro.Registry(str(Path(folder) / "r.sqlite"))
            try:
                uid = registry.add(title="Search & Rank")
                registry.db.execute("DELETE FROM aliases")
                registry.db.execute("INSERT INTO aliases VALUES ('title:searchrank', ?)", (uid,))
                self.assertEqual(registry.find(None, "Search & Rank"), uid)
            finally:
                registry.close()

    def test_summary_says_how_many_were_merged(self):
        info = {"name": "x", "date": "2026-12-11", "keywords": ["k"], "sources": ["ieee"],
                "repetidos": 7}
        self.assertIn("Repetidos unidos: 7.", resultados.summary_markdown(info, []))


if __name__ == "__main__":
    unittest.main()
