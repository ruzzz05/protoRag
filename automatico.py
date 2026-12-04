"""Pasos que siguen a una búsqueda: PDF puestos a mano, chunks desde PDF e índice del RAG.

protoV3.py lo ejecuta solo al terminar cuando está junto a este módulo (en protoRag);
con --no-rag no lo hace. También se puede lanzar suelto:

    python automatico.py [--zotero]

1. Recoge los PDF dejados en <datos>/descargas/, los reconoce por DOI o título y los
   coloca en la carpeta de su artículo.
2. Si hay artículos con PDF y sin chunks: cambia en LM Studio el LLM por GLM-OCR y los
   genera (pdf_chunks.py).
3. Si hay chunks más nuevos que el índice, lo rehace con el modelo de embeddings.
4. Deja cargado el LLM.

Usa el programa `lms` de LM Studio para cargar y descargar modelos. Si no hay nada que
hacer, no toca LM Studio.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import ingest
import pdf_chunks
import pdfs
import registro
import resultados
import zotero_local
from config import DATA_DIR, EMBED_MODEL, INDEX_DIR, LLM_MODEL, OCR_MODEL

DOWNLOADS = "descargas"
LLM_OPTIONS = ("--context-length", "8192", "--parallel", "4")
OCR_OPTIONS = ("--context-length", "8192", "--parallel", "1", "--gpu", "max")


class LmError(RuntimeError):
    pass


class LmStudio:
    """Carga y descarga modelos con el programa `lms`."""

    def __init__(self, exe=None, run=subprocess.run):
        self.exe = exe or shutil.which("lms") or shutil.which(
            "lms", path=str(Path.home() / ".lmstudio" / "bin"))
        self.run = run

    def _call(self, *arguments):
        if not self.exe:
            raise LmError("no se encuentra el programa lms de LM Studio")
        try:
            done = self.run([self.exe, *arguments], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=600)
        except (OSError, subprocess.SubprocessError) as e:
            raise LmError(str(e)) from None
        if done.returncode != 0:
            detail = " ".join((done.stderr or done.stdout or "").split())[-200:]
            raise LmError(f"lms {arguments[0]}: {detail}")
        return done.stdout

    def loaded(self):
        try:
            return {m.get("identifier") for m in json.loads(self._call("ps", "--json"))}
        except ValueError:
            raise LmError("no se entiende la respuesta de lms ps") from None

    def start_server(self):
        self._call("server", "start")

    def ensure(self, model, *options):
        if model not in self.loaded():
            self._call("load", model, *options, "--identifier", model, "-y")

    def unload(self, model):
        if model in self.loaded():
            self._call("unload", model)


# ------------------------------------------------------------- PDF puestos a mano
def read_pdf(path):
    """(páginas, texto de las dos primeras) de un PDF."""
    import pymupdf

    with pymupdf.open(path) as doc:
        return doc.page_count, " ".join(doc[i].get_text() for i in range(min(2, doc.page_count)))


def _squash(text):
    plain = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", plain.lower().replace("&", "and"))


def _match(text, records):
    """El único artículo cuyo DOI o título aparece en el texto, o None."""
    spaceless = re.sub(r"\s+", "", text.lower())
    by_doi = [r for r in records if r["doi"] and re.search(
        re.escape(r["doi"].lower()) + r"(?!\d)", spaceless)]
    if len(by_doi) == 1:
        return by_doi[0]
    squashed = _squash(text)
    by_title = [r for r in records
                if len(_squash(r["title"])) > 15 and _squash(r["title"]) in squashed]
    return by_title[0] if len(by_title) == 1 else None


def _keys(record):
    return set(registro.aliases(record["doi"], record["title"]))


def _has_pdf(record):
    folder = record.get("folder") or ""
    return (pdfs.is_pdf(record.get("pdf_path"))
            or bool(folder) and pdfs.is_pdf(os.path.join(folder, "document.pdf")))


def place_downloads(data_dir, read=read_pdf, show=print):
    """Coloca los PDF de <datos>/descargas/. Devuelve las búsquedas que han cambiado."""
    files = sorted((data_dir / DOWNLOADS).glob("*.pdf"))
    if not files:
        return []
    runs = {}
    for path in sorted(data_dir.glob("busquedas/*/resultados.json")):
        runs[str(path.parent)] = resultados.load_run(str(path.parent))
    relevant = [r for _, records in runs.values() for r in records if r["relevant"] is True]
    done = set().union(*(_keys(r) for r in relevant if _has_pdf(r)), set())
    missing = []
    for record in relevant:
        if not _keys(record) & done and not any(_keys(record) & _keys(m) for m in missing):
            missing.append(record)

    changed = set()
    for path in files:
        record = None
        if pdfs.is_pdf(str(path)):
            try:
                pages, text = read(path)
            except Exception as e:
                show(f"        {path.name}: no se puede leer ({type(e).__name__})")
                continue
            # Una sola página suele ser la vista previa de un artículo sin acceso.
            record = _match(text, missing) if pages > 1 else None
        if record is None:
            show(f"        {path.name}: sin identificar; se queda en {DOWNLOADS}/")
            continue
        missing.remove(record)
        folder = Path(record["folder"] or data_dir / record["source"]
                      / record["id"].replace("/", "_"))
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "document.pdf"
        shutil.move(str(path), str(target))
        show(f"        {path.name}: colocado ({record['title'][:60]})")
        for run_dir, (_, records) in runs.items():
            for other in records:
                if other["relevant"] is True and _keys(other) & _keys(record):
                    other.update(folder=str(folder), pdf_path=str(target), pdf_origin="manual")
                    changed.add(run_dir)
        pdfs._update_metadata(str(folder), str(target), "manual")

    registry_path = data_dir / "registro.sqlite"
    registry = registro.Registry(str(registry_path)) if registry_path.exists() else None
    for run_dir in sorted(changed):
        info, records = runs[run_dir]
        resultados.save_run(run_dir, info, records)
        pdfs._write_pending(run_dir, [r for r in records
                                      if r["relevant"] is True and not _has_pdf(r)])
        if registry:
            for r in records:
                uid = registry.find(r["doi"], r["title"]) if r["relevant"] is True else None
                if uid:
                    registry.save_files(uid, r["folder"], r["pdf_path"])
    if registry:
        registry.close()
    return sorted(changed)


# ------------------------------------------------------------------------ índice
def index_outdated(data_dir, index_dir):
    """True si hay chunks y el índice falta o es anterior a alguno."""
    chunks = ingest.find_chunk_files(data_dir)
    if not chunks:
        return False
    vectors = index_dir / "vectors.npy"
    if not vectors.is_file():
        return True
    built = vectors.stat().st_mtime
    return any(path.stat().st_mtime > built for path in chunks)


# ------------------------------------------------------------------------- pasos
def run(zotero=False, data_dir=DATA_DIR, index_dir=INDEX_DIR, lm=None, show=print,
        make_chunks=None, build=None, export=None, read_pdf=read_pdf):
    """Ejecuta los pasos que hagan falta. Un fallo en uno se explica y no se propaga."""
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    show("")
    show("RAG: PDF puestos a mano, chunks desde PDF e índice")
    try:
        changed = place_downloads(data_dir, read=read_pdf, show=show)
    except Exception as e:
        show(f"        No se pudieron colocar los PDF de {DOWNLOADS}/: {e}")
        changed = []
    if zotero:
        for run_dir in changed:
            try:
                (export or zotero_local.export_run)(run_dir)
            except Exception as e:
                show(f"        No se pudo enviar a Zotero: {e}")

    pending = pdf_chunks.find_pending(data_dir)
    if pending and make_chunks is None and importlib.util.find_spec("pymupdf4llm") is None:
        show("        Falta pymupdf4llm (pip install -r requirements.txt): sin chunks de PDF.")
        pending = []
    if not pending and not index_outdated(data_dir, index_dir):
        show("        Nada que hacer: chunks e índice al día.")
        return

    lm = lm or LmStudio()
    try:
        lm.start_server()
    except LmError as e:
        show(f"        No se puede manejar LM Studio ({e}). Pasos a mano: ver README.")
        return
    try:
        if pending:
            show(f"        {len(pending)} artículos sin chunks: se cambia {LLM_MODEL} "
                 f"por {OCR_MODEL} (carga alta para el equipo)")
            try:
                lm.unload(LLM_MODEL)
                lm.ensure(OCR_MODEL, *OCR_OPTIONS)
                (make_chunks or pdf_chunks.main)(["--dir", str(data_dir)])
            except (Exception, SystemExit) as e:
                show(f"        No se generaron todos los chunks con {OCR_MODEL}: {e}")
            finally:
                try:
                    lm.unload(OCR_MODEL)
                except LmError as e:
                    show(f"        {e}")
        if index_outdated(data_dir, index_dir):
            show("        Rehaciendo el índice (puede tardar más de un cuarto de hora)...")
            try:
                lm.ensure(EMBED_MODEL)
                (build or ingest.build_index)()
            except (Exception, SystemExit) as e:
                show(f"        No se pudo rehacer el índice: {e}")
    finally:
        try:
            lm.ensure(LLM_MODEL, *LLM_OPTIONS)
        except LmError as e:
            show(f"        No se pudo volver a cargar {LLM_MODEL}: {e}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="PDF a mano, chunks desde PDF e índice.")
    parser.add_argument("--zotero", action="store_true",
                        help="enviar a Zotero los PDF colocados")
    try:
        run(zotero=parser.parse_args().zotero)
    except KeyboardInterrupt:
        raise SystemExit("\nInterrumpido. Lo hecho queda guardado.")
