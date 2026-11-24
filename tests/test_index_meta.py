"""Pruebas de los prefijos de nomic y del control de modelo del índice (sin LM Studio).

Ejecutar desde la carpeta del módulo:
    python -m unittest discover -s tests -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import index_meta  # noqa: E402
import ingest  # noqa: E402
import retrieve  # noqa: E402


class FakeEmbeddings:
    def __init__(self):
        self.inputs = []

    def create(self, model, input):
        self.inputs.extend(input)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0, 0.0, 0.0]) for _ in input])


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


def make_index_dir(n=2, with_meta=True, model="m1", doc="d: ", query="q: "):
    d = Path(tempfile.mkdtemp(prefix="protoRag_idx_"))
    records = [{"id": f"c{i}", "arxiv_id": "x", "type": "paragraph",
                "embed_text": f"texto {i}", "text": f"texto {i}"} for i in range(n)]
    (d / "records.json").write_text(json.dumps(records), encoding="utf-8")
    np.save(d / "vectors.npy", np.ones((n, 3), dtype=np.float32))
    if with_meta:
        (d / "meta.json").write_text(json.dumps({
            "embed_model": model, "doc_prefix": doc, "query_prefix": query,
            "n_records": n, "dim": 3}), encoding="utf-8")
    return d


class Prefixes(unittest.TestCase):
    def test_documents_get_prefix(self):
        client = FakeClient()
        with mock.patch.object(ingest, "EMBED_DOC_PREFIX", "search_document: "):
            ingest.embed_texts(client, ["uno", "dos"])
        self.assertEqual(client.embeddings.inputs,
                         ["search_document: uno", "search_document: dos"])

    def test_empty_prefix_leaves_text_unchanged(self):
        client = FakeClient()
        with mock.patch.object(ingest, "EMBED_DOC_PREFIX", ""):
            ingest.embed_texts(client, ["uno"])
        self.assertEqual(client.embeddings.inputs, ["uno"])

    def test_query_gets_prefix(self):
        d = make_index_dir(with_meta=False)
        with redirect_stderr(io.StringIO()):
            index = retrieve.Index(d)
        client = FakeClient()
        index._client = client
        with mock.patch.object(retrieve, "EMBED_QUERY_PREFIX", "search_query: "):
            index._embed_query("¿qué es MoE?")
        self.assertEqual(client.embeddings.inputs, ["search_query: ¿qué es MoE?"])


class MetaCheck(unittest.TestCase):
    def patch_config(self, model="m1", doc="d: ", query="q: "):
        return mock.patch.multiple(index_meta, EMBED_MODEL=model,
                                   EMBED_DOC_PREFIX=doc, EMBED_QUERY_PREFIX=query)

    def test_matching_meta_gives_no_warning(self):
        d = make_index_dir()
        with self.patch_config():
            self.assertEqual(index_meta.check_meta(d, 2, 2), ([], True))

    def test_missing_meta_warns_but_keeps_dense(self):
        d = make_index_dir(with_meta=False)
        with self.patch_config():
            warnings, dense_ok = index_meta.check_meta(d, 2, 2)
        self.assertTrue(dense_ok)
        self.assertIn("meta.json", warnings[0])

    def test_model_mismatch_disables_dense(self):
        d = make_index_dir(model="otro-modelo")
        with self.patch_config(model="m1"):
            warnings, dense_ok = index_meta.check_meta(d, 2, 2)
        self.assertFalse(dense_ok)
        self.assertIn("otro-modelo", warnings[0])

    def test_prefix_mismatch_warns_but_keeps_dense(self):
        d = make_index_dir(doc="")
        with self.patch_config(doc="d: "):
            warnings, dense_ok = index_meta.check_meta(d, 2, 2)
        self.assertTrue(dense_ok)
        self.assertIn("prefijos", warnings[0])

    def test_row_mismatch_raises(self):
        d = make_index_dir(n=2)
        with self.patch_config():
            with self.assertRaises(ValueError):
                index_meta.check_meta(d, 3, 2)

    def test_no_vectors_means_bm25_only(self):
        d = make_index_dir()
        self.assertEqual(index_meta.check_meta(d, 2, None), ([], False))

    def test_index_drops_vectors_on_model_mismatch_and_prints_warning(self):
        d = make_index_dir(model="otro-modelo")
        err = io.StringIO()
        with self.patch_config(model="m1"), redirect_stderr(err):
            with mock.patch.object(retrieve, "check_meta", index_meta.check_meta):
                index = retrieve.Index(d)
        self.assertIsNone(index.vectors)
        self.assertIn("AVISO", err.getvalue())

    def test_write_meta_roundtrip(self):
        d = Path(tempfile.mkdtemp(prefix="protoRag_meta_"))
        with self.patch_config():
            index_meta.write_meta(d, n_records=5, dim=3)
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["embed_model"], "m1")
        self.assertEqual(meta["n_records"], 5)
        self.assertEqual(meta["dim"], 3)


if __name__ == "__main__":
    unittest.main()
