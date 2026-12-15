"""Genera chunks_v3.json a partir del PDF de los artículos que no tienen código LaTeX.

PyMuPDF4LLM saca los bloques de cada página con su tipo (título, sección, texto, tabla,
fórmula...) y esos bloques pasan por el mismo constructor de chunks que usa LaTeX en
protoV3, así que el formato es el mismo. GLM-OCR, en LM Studio, convierte las fórmulas
a LaTeX y lee las páginas sin texto (escaneadas).

Uso:
    python pdf_chunks.py                 todos los artículos con PDF y sin chunks
    python pdf_chunks.py <id> [<id>...]  solo esas carpetas
    --limit N   como mucho N artículos
    --force     rehacer los que ya se generaron desde PDF (los de LaTeX no se tocan)
    --no-ocr    sin GLM-OCR: las fórmulas quedan como texto y no se leen escaneos
    --separar   en los ya generados, saca de la ecuación el texto que se le pegó detrás

Cada chunk lleva "source_format": "pdf". Los campos que el PDF no guarda (refs, cites,
labels) quedan vacíos.
"""
import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

import openai

import pdfs
import protoV3
from config import DATA_DIR, LM_API_KEY, LM_BASE_URL, OCR_MODEL

CHUNKS_FILE = "chunks_v3.json"
FORMULA_PROMPT = "Formula Recognition:"
PAGE_PROMPT = "Text Recognition:"
SCANNED_BELOW = 200   # caracteres: una página con menos texto se lee como imagen
# Si más de la mitad de las páginas son así, el documento es un escaneo y también se
# leen como imagen las que traen algo más de texto.
SCANNED_DOC_BELOW = 1000
FORMULA_DPI, PAGE_DPI = 220, 110
FORMULA_TOKENS, PAGE_TOKENS = 600, 3000

STAMP = re.compile(r"Authorized licensed use limited to.*?Restrictions apply\.?", re.S)
NUMBERED = re.compile(r"^(?:(?P<num>\d+(?:\.\d+)*)\.?|(?P<roman>[IVXL]+)\.|(?P<letter>[A-Z])\.)\s+"
                      r"(?P<title>\S.*)$")
APPENDIX = re.compile(r"^(?:(?i:appendix)\s+)?(?P<letter>[A-Z])(?P<sub>(?:\.\d+)*)\.?:?\s+"
                      r"(?P<title>\S.*)$")
RESULT = re.compile(r"^(Theorem|Lemma|Proposition|Corollary|Definition|Remark|Example|"
                    r"Assumption|Conjecture)\s+(\d+(?:\.\d+)*)\b")
# Tipo de bloque de PyMuPDF4LLM -> tipo propio. "picture" no aporta texto.
KINDS = {"title": "title", "section-header": "heading", "text": "text", "list-item": "list",
         "table": "table", "caption": "caption", "formula": "formula", "footnote": "footnote",
         "page-header": "noise", "page-footer": "noise", "code": "code"}


class PdfChunksError(RuntimeError):
    pass


# ----------------------------------------------------------------------- texto
def clean(text):
    """Quita el sello de descarga, marcas de Markdown y cortes de línea o de palabra."""
    text = STAMP.sub(" ", text or "")
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    text = re.sub(r"\*\*|__", "", text)
    return re.sub(r"[ \t]*\n[ \t]*", " ", text).strip()


def heading_info(text):
    """(nivel, título, numerado) a partir del texto de un título."""
    text = clean(text).lstrip("# ").strip()
    found = NUMBERED.match(text)
    if not found:
        return "section", text, False
    if found["num"]:
        level = ("section", "subsection", "subsubsection")[min(found["num"].count("."), 2)]
    else:
        level = "section" if found["roman"] else "subsection"
    return level, found["title"].strip(), True


def article_ids(name):
    """(id, versión) a partir del nombre de la carpeta del artículo."""
    found = re.match(r"^(\d{4}\.\d{4,5})(v\d+)$", name)
    return (found[1], found[2]) if found else (name, "v1")


def _split_headings(blocks):
    """Separa los bloques de título que traen dos: "3 Experiments / 3.1 Setup"."""
    for block in blocks:
        if block["kind"] != "heading":
            yield block
            continue
        for part in re.split(r"\n(?=\d+(?:\.\d+)+\.?\s)", block["text"]):
            yield {**block, "text": part}


# ---------------------------------------------------------------------- chunks
def build(blocks, article_id, version):
    """Bloques {"kind", "text", "page", "bbox"[, "latex"]} -> lista de chunks."""
    builder = protoV3._ChunkBuilder(article_id, version, {}, dict(protoV3._STATIC_ENV_TYPES))
    # En PDF el "where ..." de después puede ser un párrafo entero: no se pega a la fórmula.
    builder.merge_into_equations = False
    mode = "front"            # front, abstract, body o references
    caption = None            # pie de tabla pendiente de su tabla
    after_references = False
    for block in _split_headings(blocks):
        kind, raw = block["kind"], block["text"]
        if kind in ("noise", "footnote", "title"):
            continue
        text = clean(raw)
        if not text and kind != "formula":
            continue

        if kind == "heading":
            level, title, numbered = heading_info(raw)
            lettered = APPENDIX.match(text.lstrip("# ").strip())
            # Tras las referencias, "A ..." y "A.1 ..." son apéndices.
            if after_references and lettered:
                if not builder.appendix:
                    builder.appendix, builder.sec_counter = True, 0
                    builder.section = builder.subsection = None
                level = "subsection" if lettered["sub"] else "section"
                title, numbered = lettered["title"], True
            plain = title.lower().strip(" .:")
            if re.fullmatch(r"(?:\S\s+)+\S", plain):   # "A B S T R A C T" de Elsevier
                plain = re.sub(r"\s+", "", plain)
            if plain == "articleinfo":
                continue
            if plain == "abstract":
                mode = "abstract"
                continue
            if plain in ("references", "bibliography"):
                mode, after_references = "references", True
            else:
                mode = "body"
                if re.match(r"appendi(x|ces)", plain) and not builder.appendix:
                    builder.appendix, builder.sec_counter = True, 0
                    builder.section = builder.subsection = None
            builder.handle_heading({"level": level, "title": title, "star": not numbered,
                                    "text": text.lstrip("# "), "labels": []})
            continue

        if mode == "references":
            for entry in re.split(r"(?=(?:^|\s)\[\d+\]\s)", text):
                builder.emit("bibliography", "bibitem", entry, labels=[])
            continue

        if kind == "text" and mode in ("front", "abstract"):
            inline = re.match(r"^abstract\s*[—\-–:.]\s*(.+)$", text, re.I | re.S)
            if inline or mode == "abstract":
                builder.emit("abstract", None, inline[1] if inline else text,
                             label="Abstract", labels=[])
                mode = "front"
            else:
                builder.emit("frontmatter", None, text, labels=[])
        elif kind == "text":
            result = RESULT.match(text)
            if result:
                name = f"{result[1]} {result[2]}"
                chunk_id = builder.emit("math_result", result[1].lower(), text, label=name,
                                        numbered=True, labels=[])
                builder.result_by_name[name.lower()] = chunk_id
                builder.last_result = chunk_id
            elif re.match(r"^Proof\b", text):
                builder.emit("proof", None, text, label="Proof",
                             proves=builder.last_result, labels=[])
            else:
                builder.handle_text({"text": text})
        elif kind == "formula":
            latex = (block.get("latex") or text).strip()
            builder.emit("equation", "display", latex, numbered=False, split=False, labels=[])
        elif kind == "list":
            builder.emit("list", "itemize", STAMP.sub(" ", raw), labels=[])
        elif kind == "code":
            builder.emit("code", "verbatim", STAMP.sub(" ", raw), labels=[])
        elif kind == "table":
            builder.emit("table", "table", STAMP.sub(" ", raw), title=caption,
                         numbered=bool(caption), labels=[])
            caption = None
        elif kind == "caption":
            if re.match(r"^(table|tab\.)", text, re.I):
                last = builder.chunks[-1] if builder.chunks else None
                if last and last["type"] == "table" and not last["title"]:
                    last["title"] = text
                else:
                    caption = text
            else:
                builder.emit("figure", "figure", text, title=text, numbered=True, labels=[])
    chunks = builder.finish()
    for chunk in chunks:
        chunk["source_format"] = "pdf"
    return chunks


def split_equation_tails(chunks):
    """Separa de su ecuación el texto que se le pegó detrás, en chunks ya generados.

    Solo las ecuaciones con LaTeX ("$$ ... $$"): lo que sigue al último "$$" pasa a un
    párrafo propio. Devuelve (chunks nuevos, cuántas ecuaciones se separaron).
    """
    out, done = [], 0
    for chunk in chunks:
        text = chunk["text"].strip()
        merged = chunk.get("merged_ids") or []
        roles = chunk.get("merged_roles") or []
        if (chunk["type"] != "equation" or not text.startswith("$$") or text.count("$$") < 2
                or "continuation" not in roles):
            out.append(chunk)
            continue
        head, tail = text.rsplit("$$", 1)
        tail = tail.strip()
        if not tail:
            out.append(chunk)
            continue
        done += 1
        # lead_in no puede haber (el texto empieza por $$); los ids absorbidos son continuaciones
        ids = list(merged)
        pieces = tail.split("\n")
        if len(pieces) != len(ids):
            pieces, ids = [tail], ids[:1]
        kept = {k: v for k, v in chunk.items() if k not in ("merged_ids", "merged_roles")}
        kept["text"] = head + "$$"
        kept["refs"], kept["cites"] = [], []
        out.append(kept)
        for cid, piece in zip(ids, pieces):
            number = re.search(r"_b(\d+)$", cid)
            out.append({**kept, "chunk_id": cid, "type": "paragraph", "subtype": "continuation",
                        "label": None, "title": None, "numbered": None, "labels": [],
                        "text": piece.strip(), "part": None,
                        "block_index": int(number[1]) if number else chunk["block_index"]})
    return out, done


# ------------------------------------------------------------------------- PDF
def extract_blocks(pdf_path):
    """(bloques, número de páginas) de un PDF, con PyMuPDF4LLM."""
    import pymupdf          # aquí para que el resto funcione sin estas librerías
    import pymupdf4llm

    data = json.loads(pymupdf4llm.to_json(str(pdf_path), use_ocr=False))
    blocks = []
    with pymupdf.open(pdf_path) as doc:
        for page in data["pages"]:
            sheet = doc[page["page_number"] - 1]
            for box in page["boxes"]:
                kind = KINDS.get(box["boxclass"])
                if kind is None:
                    continue
                area = [box["x0"], box["y0"], box["x1"], box["y1"]]
                if kind == "table" and box.get("table"):
                    text = box["table"]["markdown"]
                else:
                    text = sheet.get_text("text", clip=pymupdf.Rect(area)).strip()
                blocks.append({"kind": kind, "text": text, "page": page["page_number"],
                               "bbox": area})
        return blocks, doc.page_count


def render_png(pdf_path, page, bbox=None):
    """Imagen PNG de una página (desde 1) o de una zona suya."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        sheet = doc[page - 1]
        if bbox is None:
            return sheet.get_pixmap(dpi=PAGE_DPI).tobytes("png")
        area = pymupdf.Rect(bbox) + (-4, -4, 4, 4)
        return sheet.get_pixmap(clip=area, dpi=FORMULA_DPI).tobytes("png")


# ------------------------------------------------------------------------- OCR
class GlmOcr:
    """GLM-OCR servido por LM Studio."""

    def __init__(self, base_url=LM_BASE_URL, model=OCR_MODEL, client=None):
        self.model = model
        self.client = client or openai.OpenAI(base_url=base_url, api_key=LM_API_KEY,
                                              timeout=600)

    def available(self):
        try:
            return any(m.id == self.model for m in self.client.models.list().data)
        except openai.OpenAIError:
            return False

    def read(self, png, prompt):
        """(texto, motivo de fin) de una imagen."""
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        tokens = FORMULA_TOKENS if prompt == FORMULA_PROMPT else PAGE_TOKENS
        reply = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=tokens,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt}]}])
        choice = reply.choices[0]
        return (choice.message.content or "").strip(), choice.finish_reason


def _page_blocks(text, page):
    blocks = []
    for part in re.split(r"\n\s*\n", text):
        part = part.strip()
        if not part:
            continue
        title = "\n" not in part and len(part) < 80 and NUMBERED.match(part)
        blocks.append({"kind": "heading" if title else "text", "text": part, "page": page,
                       "bbox": None})
    return blocks


def add_ocr(blocks, pages, render, ocr):
    """Lee las páginas sin texto y pone 'latex' a las fórmulas. Modifica 'blocks'."""
    counts = {"formulas": 0, "pages": 0}
    length = {page: sum(len(clean(b["text"])) for b in blocks if b["page"] == page)
              for page in range(1, pages + 1)}
    scanned = sum(n < SCANNED_BELOW for n in length.values())
    limit = SCANNED_DOC_BELOW if scanned > pages / 2 else SCANNED_BELOW
    for page in range(1, pages + 1):
        if length[page] >= limit:
            continue
        text, finish = ocr.read(render(page), PAGE_PROMPT)
        found = _page_blocks(text, page)
        if not found:
            continue
        if finish != "stop":
            print(f"    aviso: página {page} leída solo en parte", flush=True)
        position = next((i for i, b in enumerate(blocks) if b["page"] >= page), len(blocks))
        blocks[:] = [b for b in blocks if b["page"] != page]
        blocks[position:position] = found
        counts["pages"] += 1
    for block in blocks:
        if block["kind"] == "formula" and block.get("bbox"):
            latex, finish = ocr.read(render(block["page"], block["bbox"]), FORMULA_PROMPT)
            # Una respuesta cortada es peor que el texto extraído.
            if latex and finish == "stop":
                block["latex"] = latex
                counts["formulas"] += 1
    return counts


# -------------------------------------------------------------------- carpetas
def _from_pdf(chunks_path):
    try:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(chunks) and all(c.get("source_format") == "pdf" for c in chunks)


def find_pending(data_dir, force=False, only=None):
    """Carpetas de artículo con PDF a las que generar chunks."""
    found = []
    for pattern in ("*/*/document.pdf", "*/document.pdf"):
        for pdf in data_dir.glob(pattern):
            folder = pdf.parent
            if not (folder / "metadata.json").is_file() or not pdfs.is_pdf(str(pdf)):
                continue
            if only and folder.name not in only:
                continue
            chunks = folder / CHUNKS_FILE
            if chunks.exists() and not (force and _from_pdf(chunks)):
                continue
            found.append(folder)
    return sorted(found, key=lambda f: f.name)


def process_article(folder, extract=None, ocr=None, force=False):
    """Escribe <folder>/chunks_v3.json a partir de document.pdf. Devuelve un recuento."""
    folder = Path(folder)
    target = folder / CHUNKS_FILE
    if target.exists() and not (force and _from_pdf(target)):
        raise PdfChunksError(f"{folder.name} ya tiene chunks; no se sobrescriben")
    pdf = folder / "document.pdf"
    blocks, pages = (extract or extract_blocks)(pdf)
    counts = {"formulas": 0, "pages": 0}
    if ocr:
        counts = add_ocr(blocks, pages,
                         lambda page, bbox=None: render_png(pdf, page, bbox), ocr)
    chunks = build(blocks, *article_ids(folder.name))
    if not any(c["type"] == "paragraph" for c in chunks):
        raise PdfChunksError(f"{folder.name}: no sale ningún párrafo")
    part = target.with_suffix(".part")
    part.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    part.replace(target)
    return {"chunks": len(chunks), "paginas": pages, "formulas": counts["formulas"],
            "paginas_ocr": counts["pages"],
            "secciones": len({c["section_title"] for c in chunks if c["section_title"]})}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chunks desde PDF (sin LaTeX).")
    parser.add_argument("ids", nargs="*", help="nombres de carpeta de artículo")
    parser.add_argument("--dir", type=Path, default=DATA_DIR, help="carpeta de datos")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true",
                        help="rehacer los generados desde PDF")
    parser.add_argument("--no-ocr", action="store_true", help="no usar GLM-OCR")
    parser.add_argument("--separar", action="store_true",
                        help="separar de su ecuación el texto pegado detrás, en los chunks "
                             "ya generados desde PDF (sin OCR ni PDF)")
    args = parser.parse_args(argv)

    if args.separar:
        total = files = 0
        for path in sorted(args.dir.glob("*/*/" + CHUNKS_FILE)):
            if not _from_pdf(path):
                continue
            chunks, done = split_equation_tails(json.loads(path.read_text(encoding="utf-8")))
            if done:
                part = path.with_suffix(".part")
                part.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
                part.replace(path)
                total, files = total + done, files + 1
        print(f"Ecuaciones separadas: {total} en {files} artículos.")
        return {"separadas": total}

    ocr = None
    if not args.no_ocr:
        ocr = GlmOcr()
        if not ocr.available():
            raise SystemExit(
                f"LM Studio no responde o no tiene el modelo «{ocr.model}». Arranca el "
                "servidor y carga GLM-OCR, o usa --no-ocr.")
    folders = find_pending(args.dir, force=args.force, only=set(args.ids) or None)
    folders = folders[:args.limit] if args.limit else folders
    print(f"Artículos por procesar: {len(folders)}", flush=True)
    summary = {"hechos": 0, "fallidos": []}
    for number, folder in enumerate(folders, start=1):
        start = time.time()
        try:
            r = process_article(folder, ocr=ocr, force=args.force)
        except openai.APIConnectionError:
            raise SystemExit("Se perdió la conexión con LM Studio. Lo hecho queda guardado: "
                             "vuelve a ejecutar para seguir.")
        except Exception as e:  # un PDF dañado no impide seguir con los demás
            summary["fallidos"].append(folder.name)
            print(f"[{number}/{len(folders)}] {folder.name}: FALLO {type(e).__name__}: {e}",
                  flush=True)
            continue
        summary["hechos"] += 1
        print(f"[{number}/{len(folders)}] {folder.name}: {r['chunks']} chunks, "
              f"{r['secciones']} secciones, {r['formulas']} fórmulas, "
              f"{r['paginas_ocr']} páginas leídas como imagen, "
              f"{time.time() - start:.0f} s", flush=True)
    print(f"Hechos: {summary['hechos']}. Fallidos: {len(summary['fallidos'])}.")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nInterrumpido. Lo hecho queda guardado.")
