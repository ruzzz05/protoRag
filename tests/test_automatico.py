"""Pasos automáticos tras la búsqueda (sin red, sin LM Studio y sin PDF reales)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import automatico  # noqa: E402
import protoV3  # noqa: E402
import resultados  # noqa: E402
from config import EMBED_MODEL, LLM_MODEL, OCR_MODEL  # noqa: E402

PDF = b"%PDF-1.7 articulo"


class FakeLm:
    def __init__(self, loaded=(LLM_MODEL,), broken=()):
        self.models = set(loaded)
        self.broken = set(broken)
        self.log = []

    def start_server(self):
        self.log.append("server")

    def ensure(self, model, *options):
        if model in self.broken:
            raise automatico.LmError(f"no está {model}")
        if model not in self.models:
            self.log.append(f"load {model}")
            self.models.add(model)

    def unload(self, model):
        if model in self.models:
            self.log.append(f"unload {model}")
            self.models.discard(model)


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="protoRag_auto_"))
        self.data = self.root / "outputs"
        self.index = self.root / "index"
        self.downloads = self.data / "descargas"
        self.downloads.mkdir(parents=True)
        self.lines = []

    def article(self, ident="ieee_a", doi="10.1109/a", title="Mixture of experts tuning",
                pdf=False, chunks=False):
        folder = self.data / "ieee" / ident
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps({"title": title}), encoding="utf-8")
        if pdf:
            (folder / "document.pdf").write_bytes(PDF)
        if chunks:
            (folder / "chunks_v3.json").write_text("[]", encoding="utf-8")
        record = resultados.new_record(protoV3.PaperRecord(
            "ieee", ident, title, authors=["Ana Pérez"], doi=doi))
        record.update(relevant=True, folder=str(folder),
                      pdf_path=str(folder / "document.pdf") if pdf else None)
        return record

    def save(self, *records, name="2026-12-04_100000_x"):
        run = self.data / "busquedas" / name
        run.mkdir(parents=True, exist_ok=True)
        info = {"name": "x", "date": "2026-12-04", "keywords": ["k"], "sources": ["ieee"]}
        resultados.save_run(str(run), info, list(records))
        return run

    def run_steps(self, lm, **extra):
        self.chunked, self.built, self.exported = [], [], []

        def make_chunks(argv):
            self.assertIn(OCR_MODEL, lm.models)
            self.assertNotIn(LLM_MODEL, lm.models)  # no caben los dos
            for folder in automatico.pdf_chunks.find_pending(self.data):
                self.chunked.append(folder.name)
                (folder / "chunks_v3.json").write_text("[]", encoding="utf-8")

        def build():
            self.assertIn(EMBED_MODEL, lm.models)
            self.built.append(True)

        options = dict(data_dir=self.data, index_dir=self.index, lm=lm,
                       show=self.lines.append, make_chunks=make_chunks, build=build,
                       export=self.exported.append,
                       read_pdf=lambda path: (8, path.read_bytes().decode("latin-1")))
        options.update(extra)
        return automatico.run(**options)


class Steps(Base):
    def test_chunks_then_index_and_leaves_the_llm_loaded(self):
        self.save(self.article(pdf=True))
        lm = FakeLm()
        self.run_steps(lm)
        self.assertEqual((self.chunked, self.built), (["ieee_a"], [True]))
        self.assertEqual(lm.models - {EMBED_MODEL}, {LLM_MODEL})
        self.assertLess(lm.log.index(f"unload {LLM_MODEL}"), lm.log.index(f"load {OCR_MODEL}"))

    def test_nothing_to_do_does_not_touch_lm_studio(self):
        self.save(self.article(pdf=True, chunks=True))
        self.index.mkdir()
        (self.index / "vectors.npy").write_bytes(b"x")
        later = os.path.getmtime(self.data / "ieee/ieee_a/chunks_v3.json") + 60
        os.utime(self.index / "vectors.npy", (later, later))
        lm = FakeLm()
        self.run_steps(lm)
        self.assertEqual((lm.log, self.chunked, self.built), ([], [], []))

    def test_newer_chunks_make_the_index_outdated(self):
        self.article(pdf=True, chunks=True)
        self.index.mkdir()
        (self.index / "vectors.npy").write_bytes(b"x")
        os.utime(self.index / "vectors.npy", (1, 1))
        self.assertTrue(automatico.index_outdated(self.data, self.index))

    def test_without_ocr_model_the_llm_is_restored_and_index_still_built(self):
        self.save(self.article(pdf=True), self.article("ieee_b", "10.1109/b", "Other",
                                                       pdf=True, chunks=True))
        lm = FakeLm(broken={OCR_MODEL})
        self.run_steps(lm)
        self.assertEqual((self.chunked, self.built), ([], [True]))
        self.assertIn(LLM_MODEL, lm.models)
        self.assertTrue(any(OCR_MODEL in line for line in self.lines))

    def test_failure_while_chunking_still_restores_the_llm(self):
        self.save(self.article(pdf=True))
        lm = FakeLm()

        def boom(argv):
            raise SystemExit("sin conexión")

        self.run_steps(lm, make_chunks=boom)
        self.assertIn(LLM_MODEL, lm.models)
        self.assertNotIn(OCR_MODEL, lm.models)


class Downloads(Base):
    def drop(self, name, text):
        (self.downloads / name).write_bytes(PDF + b" " + text.encode("latin-1"))

    def test_places_manual_pdfs_by_doi_or_title(self):
        by_doi = self.article("ieee_a", "10.1109/abc.1", "First title about experts")
        by_title = self.article("ieee_b", "10.1109/zzz", "Second title about routers")
        run = self.save(by_doi, by_title)
        self.drop("raro1.pdf", "texto doi: 10.1109/ABC.1 mas texto")
        self.drop("raro2.pdf", "Second Title About Routers\nAna")
        self.drop("ajeno.pdf", "factura de la luz 10.1109/abc.12")
        self.run_steps(FakeLm(), zotero=True)
        self.assertEqual(sorted(p.name for p in self.downloads.iterdir()), ["ajeno.pdf"])
        saved = resultados.load_run(str(run))[1]
        self.assertTrue(all(r["pdf_origin"] == "manual" for r in saved))
        self.assertTrue(all(Path(r["pdf_path"]).is_file() for r in saved))
        self.assertEqual(self.exported, [str(run)])
        self.assertEqual(sorted(self.chunked), ["ieee_a", "ieee_b"])
        self.assertFalse((run / "pdf_pendientes.md").exists())
        self.assertTrue(any("ajeno.pdf" in line for line in self.lines))

    def test_one_page_previews_are_not_used(self):
        self.save(self.article("ieee_a", "10.1109/abc.1"))
        self.drop("vista.pdf", "10.1109/abc.1")
        self.run_steps(FakeLm(), read_pdf=lambda path: (1, path.read_bytes().decode("latin-1")))
        self.assertTrue((self.downloads / "vista.pdf").exists())


class LmCommand(unittest.TestCase):
    def test_loads_only_what_is_missing(self):
        calls = []

        def fake(arguments, **_):
            calls.append(arguments[1:])
            listing = json.dumps([{"identifier": "ya"}])
            return SimpleNamespace(returncode=0, stdout=listing, stderr="")

        lm = automatico.LmStudio(exe="lms", run=fake)
        lm.ensure("ya")
        lm.ensure("nuevo", "--parallel", "1")
        lm.unload("otro")
        self.assertEqual([c for c in calls if c[0] != "ps"],
                         [["load", "nuevo", "--parallel", "1", "--identifier", "nuevo", "-y"]])

    def test_failed_load_is_an_error(self):
        def fake(arguments, **_):
            failed = arguments[1] == "load"
            return SimpleNamespace(returncode=int(failed), stdout="[]", stderr="Model not found")

        with self.assertRaises(automatico.LmError):
            automatico.LmStudio(exe="lms", run=fake).ensure("nada")


class AfterSearch(unittest.TestCase):
    def test_protoV3_runs_the_steps_unless_disabled(self):
        with mock.patch.object(automatico, "run") as steps:
            protoV3.after_search(SimpleNamespace(no_rag=True, zotero=False))
            protoV3.after_search(SimpleNamespace(no_rag=False, zotero=True))
        self.assertEqual(steps.call_count, 1)
        self.assertTrue(steps.call_args.kwargs["zotero"])


if __name__ == "__main__":
    unittest.main()
