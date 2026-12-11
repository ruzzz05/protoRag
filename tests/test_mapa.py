"""Mapa 3D del índice (con índices diminutos inventados, sin LM Studio)."""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ingest  # noqa: E402
import mapa  # noqa: E402


def make_index(n, text="the router balances the experts"):
    folder = Path(tempfile.mkdtemp(prefix="protoRag_mapa_"))
    sources = ["2404.15159", "ieee_10.1109_a", "springer_10.1007_b", "sciencedirect_10.1016_c"]
    records = [{
        "id": f"c{i}", "arxiv_id": sources[i % 4], "title": f"Paper {sources[i % 4]}",
        "section": "1", "section_title": "Intro",
        "type": "article" if i < 4 else "paragraph", "label": None,
        "text": f"{text} number {i}",
    } for i in range(n)]
    vectors = np.random.default_rng(0).normal(size=(n, 16)).astype(np.float32)
    np.save(folder / "vectors.npy", vectors)
    (folder / "records.json").write_text(json.dumps(records), encoding="utf-8")
    return folder


def data_of(path):
    html = path.read_text(encoding="utf-8")
    found = re.search(r'<script id="datos" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(found[1])


class Map(unittest.TestCase):
    def test_writes_one_point_per_record(self):
        folder = make_index(60)
        path = mapa.build_map(folder)
        self.assertEqual(path, folder / "mapa.html")
        data = data_of(path)
        for key in ("x", "y", "z", "topic", "source", "type", "article", "snippet"):
            self.assertEqual(len(data[key]), 60, key)
        self.assertEqual(data["sources"], ["arXiv", "Science Direct", "IEEE", "Springer"])
        self.assertEqual(len(data["articles"]), 4)
        self.assertEqual(len(data["topics"]), max(data["topic"]) + 1)
        self.assertTrue(all(np.isfinite(data["x"])))

    def test_article_text_cannot_break_the_page(self):
        folder = make_index(30, text="</script><img src=x onerror=alert(1)>")
        path = mapa.build_map(folder)
        html = path.read_text(encoding="utf-8")
        self.assertNotIn("<img src=x", html)
        self.assertEqual(len(data_of(path)["x"]), 30)

    def test_tiny_index(self):
        self.assertEqual(len(data_of(mapa.build_map(make_index(2)))["x"]), 2)


class TopicNames(unittest.TestCase):
    def test_names_use_words_shared_by_many_articles_without_plural_twins(self):
        texts, ids = [], []
        for article in range(6):
            for n in range(10):
                extra = " zzzunique zzzunique" if article == 0 else ""
                texts.append(f"router routers gating placement {n}{extra}")
                ids.append(f"a{article}")
        base = np.random.default_rng(0).normal(size=(60, 4))
        labels, names = mapa.topics(base, texts, ids)
        self.assertEqual(len(labels), 60)
        for name in names:
            words = name.split(" · ")
            self.assertNotIn("zzzunique", words)
            self.assertFalse({"router", "routers"} <= set(words), name)


class FakeClient:
    def __init__(self, **_):
        self.embeddings = self

    def create(self, model, input):
        from types import SimpleNamespace
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, float(i), 0.5])
                                     for i, _ in enumerate(input)])


class AfterIndexing(unittest.TestCase):
    def build(self, build_map):
        folder = Path(tempfile.mkdtemp(prefix="protoRag_idx_"))
        records = [{"type": "paragraph", "embed_text": "a", "text": "a", "arxiv_id": "x",
                    "title": "t"}]
        with mock.patch.object(ingest, "load_records", return_value=records), \
             mock.patch.object(ingest, "INDEX_DIR", folder), \
             mock.patch.object(ingest, "OpenAI", FakeClient), \
             mock.patch.object(mapa, "build_map", build_map):
            ingest.build_index()
        return folder

    def test_indexing_draws_the_map(self):
        calls = []
        folder = self.build(lambda path: calls.append(path))
        self.assertEqual(calls, [folder])

    def test_a_map_failure_does_not_lose_the_index(self):
        def broken(path):
            raise ValueError("sin memoria")

        folder = self.build(broken)
        self.assertTrue((folder / "vectors.npy").is_file())


if __name__ == "__main__":
    unittest.main()
