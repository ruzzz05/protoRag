"""Chunks a partir de PDF (sin red, sin LM Studio y sin leer PDF reales)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ingest  # noqa: E402
import pdf_chunks  # noqa: E402

STAMP = ("Authorized licensed use limited to: UNIVERSIDAD X. Downloaded on December 01,2026 "
         "at 10:59:31 UTC from IEEE Xplore.  Restrictions apply.")
LONG = "This sentence describes the proposed method in enough detail to count as text. " * 4


def block(kind, text, page=1, **extra):
    return {"kind": kind, "text": text, "page": page, "bbox": [0, 0, 100, 20], **extra}


def paper():
    return [
        block("noise", "Journal header"),
        block("title", "A Paper About Experts"),
        block("text", "Ana Pérez, University X"),
        block("heading", "Abstract"),
        block("text", "We study mixtures of experts. " + STAMP),
        block("heading", "1\nIntroduction"),
        block("text", "Experts are use-\nful for large models."),
        block("heading", "2\nMethod"),
        block("heading", "2.1\nRouting"),
        block("text", "Theorem 1 The router is stable."),
        block("text", "Proof. It follows from the definition."),
        block("formula", "y = Wx (1)", latex="$$\ny = W x\n$$"),
        block("caption", "Table 1: Results on the benchmark."),
        block("table", "|a|b|\n|---|---|\n|1|2|"),
        block("caption", "Figure 1: Architecture."),
        block("list", "• first contribution"),
        block("footnote", "1 code available online"),
        block("heading", "References"),
        block("text", "[1] A. Author. A title. 2025. [2] B. Author. Another. 2024."),
        block("heading", "A\nExtra experiments"),
        block("heading", "A.1\nMore results"),
        block("text", "The appendix reports additional numbers for every dataset."),
    ]


class Text(unittest.TestCase):
    def test_clean_removes_stamp_and_joins_broken_words(self):
        self.assertEqual(pdf_chunks.clean("A use-\nful model. " + STAMP), "A useful model.")

    def test_heading_levels(self):
        info = pdf_chunks.heading_info
        self.assertEqual(info("3.1\nPreliminaries"), ("subsection", "Preliminaries", True))
        self.assertEqual(info("IV. METHOD"), ("section", "METHOD", True))
        self.assertEqual(info("A. Datasets"), ("subsection", "Datasets", True))
        self.assertEqual(info("**Acknowledgements**"), ("section", "Acknowledgements", False))

    def test_article_id_and_version(self):
        self.assertEqual(pdf_chunks.article_ids("2404.15159v3"), ("2404.15159", "v3"))
        self.assertEqual(pdf_chunks.article_ids("ieee_10.1109_X.2025.1"),
                         ("ieee_10.1109_X.2025.1", "v1"))


class Build(unittest.TestCase):
    def setUp(self):
        self.chunks = pdf_chunks.build(paper(), "ieee_x", "v1")

    def only(self, kind):
        return [c for c in self.chunks if c["type"] == kind]

    def test_same_fields_as_latex_chunks_and_marked_as_pdf(self):
        for field in ("chunk_id", "arxiv_id", "version", "section", "subsection",
                      "section_title", "section_role", "type", "subtype", "label", "text"):
            self.assertIn(field, self.chunks[0])
        self.assertTrue(all(c["source_format"] == "pdf" for c in self.chunks))
        ids = [c["chunk_id"] for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_abstract_sections_and_noise(self):
        [abstract] = self.only("abstract")
        self.assertEqual(abstract["text"], "We study mixtures of experts.")
        paragraph = next(c for c in self.only("paragraph") if "useful" in c["text"])
        self.assertEqual((paragraph["section"], paragraph["section_title"]),
                         ("1", "Introduction"))
        everything = " ".join(c["text"] for c in self.chunks)
        for gone in ("Journal header", "code available online", "Authorized licensed"):
            self.assertNotIn(gone, everything)

    def test_theorem_proof_equation(self):
        [result] = self.only("math_result")
        [proof] = self.only("proof")
        self.assertEqual((result["label"], result["subsection"]), ("Theorem 1", "2.1"))
        self.assertEqual(proof["proves"], result["chunk_id"])
        [equation] = self.only("equation")
        self.assertIn("y = W x", equation["text"])

    def test_table_figure_list(self):
        [table] = self.only("table")
        self.assertEqual(table["title"], "Table 1: Results on the benchmark.")
        self.assertIn("|1|2|", table["text"])
        [figure] = self.only("figure")
        self.assertEqual(figure["text"], "Figure 1: Architecture.")
        self.assertEqual(len(self.only("list")), 1)

    def test_references_and_appendix(self):
        self.assertEqual(len(self.only("bibliography")), 2)
        last = self.chunks[-1]
        self.assertEqual((last["section"], last["subsection"], last["section_role"]),
                         ("A", "A.1", "appendix"))


class EquationTails(unittest.TestCase):
    WHERE = "where W is the weight matrix of the router and y is the output of the layer."

    def blocks(self):
        return [block("heading", "1\nMethod"), block("text", "The layer computes the output."),
                block("formula", "y = Wx", latex="$$\ny = W x\n$$"),
                block("text", self.WHERE), block("text", "Next we describe the training.")]

    def test_text_after_a_formula_is_not_glued_to_it(self):
        chunks = pdf_chunks.build(self.blocks(), "ieee_x", "v1")
        [equation] = [c for c in chunks if c["type"] == "equation"]
        self.assertNotIn("weight matrix", equation["text"])
        self.assertNotIn("merged_ids", equation)
        self.assertTrue(any(c["type"] == "paragraph" and "weight matrix" in c["text"]
                            for c in chunks))

    def test_already_glued_chunks_are_split(self):
        old = {"chunk_id": "a_v1_sec1_b5", "arxiv_id": "a", "version": "v1", "section": "1",
               "subsection": None, "section_title": "Method", "section_role": "body",
               "type": "equation", "subtype": "display", "label": None, "title": None,
               "numbered": False, "labels": [], "refs": [], "cites": [], "proves": None,
               "text": "$$\ny = W x\n$$\n" + self.WHERE, "block_index": 5, "part": None,
               "merged_ids": ["a_v1_sec1_b6"], "merged_roles": ["continuation"],
               "source_format": "pdf"}
        new, count = pdf_chunks.split_equation_tails([old])
        self.assertEqual(count, 1)
        self.assertEqual([c["type"] for c in new], ["equation", "paragraph"])
        self.assertEqual(new[0]["text"], "$$\ny = W x\n$$")
        self.assertEqual((new[1]["chunk_id"], new[1]["text"]), ("a_v1_sec1_b6", self.WHERE))
        self.assertNotIn("merged_ids", new[0])
        self.assertEqual(pdf_chunks.split_equation_tails(new), (new, 0))


class RealPapers(unittest.TestCase):
    def test_letter_spaced_headings_of_elsevier(self):
        chunks = pdf_chunks.build([
            block("heading", "A R T I C L E  I N F O"),
            block("heading", "A B S T R A C T"),
            block("text", "We detect anomalies with experts."),
            block("heading", "1 Introduction"),
            block("text", "Anomalies matter in industry."),
        ], "x", "v1")
        [abstract] = [c for c in chunks if c["type"] == "abstract"]
        self.assertEqual(abstract["text"], "We detect anomalies with experts.")
        self.assertEqual([c["title"] for c in chunks if c["type"] == "heading"],
                         ["Introduction"])

    def test_two_headings_in_one_block(self):
        chunks = pdf_chunks.build([
            block("heading", "3\nExperiments\n3.1\nExperimental Setup"),
            block("text", "We use three datasets."),
        ], "x", "v1")
        self.assertEqual([(c["subtype"], c["title"]) for c in chunks if c["type"] == "heading"],
                         [("section", "Experiments"), ("subsection", "Experimental Setup")])
        self.assertEqual(chunks[-1]["section_title"], "Experiments")


class FakeOcr:
    def __init__(self, answers=None, finish="stop"):
        self.answers = answers or {}
        self.finish = finish
        self.asked = []

    def read(self, png, prompt):
        self.asked.append((png, prompt))
        return self.answers.get(prompt, "$$x$$"), self.finish


class Ocr(unittest.TestCase):
    def render(self, page, bbox=None):
        return f"png-{page}-{'zona' if bbox else 'entera'}".encode()

    def test_formulas_get_latex(self):
        blocks = [block("text", LONG), block("formula", "x (1)")]
        counts = pdf_chunks.add_ocr(blocks, 1, self.render, FakeOcr())
        self.assertEqual(blocks[1]["latex"], "$$x$$")
        self.assertEqual(counts, {"formulas": 1, "pages": 0})

    def test_truncated_answer_keeps_the_extracted_text(self):
        blocks = [block("text", LONG), block("formula", "x (1)")]
        pdf_chunks.add_ocr(blocks, 1, self.render, FakeOcr(finish="length"))
        self.assertNotIn("latex", blocks[1])

    def test_page_without_text_is_read_as_a_whole(self):
        blocks = [block("text", LONG, page=1), block("text", STAMP, page=2),
                  block("formula", "?", page=2), block("text", LONG, page=3)]
        ocr = FakeOcr({"Text Recognition:": "III. METHOD\n\nThe scanned page explains it."})
        counts = pdf_chunks.add_ocr(blocks, 3, self.render, ocr)
        self.assertEqual(counts, {"formulas": 0, "pages": 1})
        self.assertEqual([(b["page"], b["kind"]) for b in blocks],
                         [(1, "text"), (2, "heading"), (2, "text"), (3, "text")])
        self.assertEqual(ocr.asked, [(b"png-2-entera", "Text Recognition:")])

    def test_mostly_scanned_document_also_reads_pages_with_little_text(self):
        some = "A short leftover of text from the title. " * 10   # unos 400 caracteres
        blocks = [block("text", some, page=1), block("text", STAMP, page=2),
                  block("text", STAMP, page=3)]
        counts = pdf_chunks.add_ocr(blocks, 3, self.render,
                                    FakeOcr({"Text Recognition:": "Read from the image."}))
        self.assertEqual(counts["pages"], 3)
        self.assertEqual({b["text"] for b in blocks}, {"Read from the image."})

    def test_model_availability(self):
        client = SimpleNamespace(models=SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id="glm-ocr")])))
        self.assertTrue(pdf_chunks.GlmOcr(client=client).available())
        self.assertFalse(pdf_chunks.GlmOcr(model="otro", client=client).available())


class Folders(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="protoRag_pdf_"))

    def article(self, name, pdf=True, chunks=None, source="ieee"):
        folder = self.root / source / name
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(
            json.dumps({"title": name, "abstract": "Abstract text."}), encoding="utf-8")
        if pdf:
            (folder / "document.pdf").write_bytes(b"%PDF-1.7")
        if chunks is not None:
            (folder / "chunks_v3.json").write_text(json.dumps(chunks), encoding="utf-8")
        return folder

    def extract(self, _path):
        return paper(), 1

    def test_pending_articles(self):
        wanted = self.article("a")
        self.article("sin_pdf", pdf=False)
        self.article("latex", chunks=[{"type": "paragraph"}])
        done = self.article("hecho", chunks=[{"type": "paragraph", "source_format": "pdf"}])
        self.assertEqual(pdf_chunks.find_pending(self.root), [wanted])
        self.assertEqual(pdf_chunks.find_pending(self.root, force=True), [wanted, done])
        self.assertEqual(pdf_chunks.find_pending(self.root, only=["hecho"], force=True), [done])

    def test_writes_chunks_that_the_index_reads(self):
        folder = self.article("a")
        result = pdf_chunks.process_article(folder, extract=self.extract, ocr=None)
        self.assertGreater(result["chunks"], 5)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["chunks_v3.json", "document.pdf", "metadata.json"])
        with mock.patch.object(ingest, "DATA_DIR", self.root):
            records = ingest.load_records()
        self.assertIn("article", {r["type"] for r in records})
        self.assertIn("paragraph", {r["type"] for r in records})
        self.assertEqual({r["arxiv_id"] for r in records}, {"a"})

    def test_latex_chunks_are_never_overwritten(self):
        folder = self.article("latex", chunks=[{"type": "paragraph", "text": "original"}])
        with self.assertRaises(pdf_chunks.PdfChunksError):
            pdf_chunks.process_article(folder, extract=self.extract, ocr=None)
        self.assertIn("original", (folder / "chunks_v3.json").read_text(encoding="utf-8"))

    def test_nothing_is_written_without_paragraphs(self):
        folder = self.article("vacio")
        with self.assertRaises(pdf_chunks.PdfChunksError):
            pdf_chunks.process_article(
                folder, extract=lambda _p: ([block("noise", "x")], 1), ocr=None)
        self.assertFalse((folder / "chunks_v3.json").exists())

    def test_command_stops_if_the_ocr_model_is_missing(self):
        self.article("a")
        with mock.patch.object(pdf_chunks.GlmOcr, "available", return_value=False):
            with self.assertRaises(SystemExit):
                pdf_chunks.main(["--dir", str(self.root)])

    def test_command_continues_after_a_broken_article(self):
        self.article("a")
        self.article("b")

        def extract(path):
            if "a" == Path(path).parent.name:
                raise ValueError("PDF dañado")
            return paper(), 1

        with mock.patch.object(pdf_chunks, "extract_blocks", extract):
            summary = pdf_chunks.main(["--dir", str(self.root), "--no-ocr"])
        self.assertEqual((summary["hechos"], summary["fallidos"]), (1, ["a"]))


if __name__ == "__main__":
    unittest.main()
