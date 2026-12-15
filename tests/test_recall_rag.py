import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag  # noqa: E402
import recall  # noqa: E402


def hit(article, text):
    return {"arxiv_id": article, "text": text, "type": "paragraph", "label": None}


class FakeIndex:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k=6):
        return self.hits[query][:k]


class SourceLabel(unittest.TestCase):
    def test_each_source_shows_its_name_and_doi(self):
        self.assertEqual(rag.source_id("2404.15159"), "arXiv:2404.15159")
        self.assertEqual(rag.source_id("ieee_10.1109_TON.2026.3658387"),
                         "IEEE:10.1109/TON.2026.3658387")
        self.assertEqual(rag.source_id("sciencedirect_10.1016_j.knosys.2025.115086"),
                         "Science Direct:10.1016/j.knosys.2025.115086")
        self.assertEqual(rag.source_id("springer_10.1007_978-981-92-8125-1_11"),
                         "Springer:10.1007/978-981-92-8125-1_11")

    def test_context_uses_the_real_source(self):
        context = rag.format_context([hit("ieee_10.1109_X", "algo")])
        self.assertIn("IEEE:10.1109/X", context)
        self.assertNotIn("arXiv", context)


class Recall(unittest.TestCase):
    def test_recall_and_mrr(self):
        index = FakeIndex({
            "a": [hit("1", "Saves  40% of\nmemory")],
            "b": [hit("9", "otro"), hit("2", "dato"), hit("2", "la cifra es 18")],
            "c": [hit("9", "otro")],
        })
        questions = [
            {"pregunta": "a", "articulo": "1", "texto": "40% OF memory"},
            {"pregunta": "b", "articulo": "2", "texto": "18"},
            {"pregunta": "c", "articulo": "3"},
        ]
        result = recall.evaluate(index, questions)
        self.assertEqual(result["ranks"], [1, 3, None])
        self.assertAlmostEqual(result["recall"][1], 1 / 3)
        self.assertAlmostEqual(result["recall"][3], 2 / 3)
        self.assertAlmostEqual(result["mrr"], (1 + 1 / 3) / 3)
        self.assertIn("c (3)", recall.report(questions, result))

    def test_without_text_the_article_is_enough(self):
        self.assertEqual(recall.first_rank([hit("9", "x"), hit("2", "y")], {"articulo": "2"}), 2)

    def test_incomplete_question_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preguntas.json"
            path.write_text(json.dumps([{"pregunta": "sin artículo"}]), encoding="utf-8")
            with self.assertRaises(SystemExit):
                recall.load_questions(path)


if __name__ == "__main__":
    unittest.main()
