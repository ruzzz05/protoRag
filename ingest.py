"""Construye el índice a partir de chunks_v3.json y metadata.json."""
import json
import re
import sys

import numpy as np
from openai import OpenAI

from config import (DATA_DIR, EMBED_BATCH, EMBED_DOC_PREFIX, EMBED_MAX_CHARS,
                    EMBED_MODEL, EXCLUDED_TYPES, INDEX_DIR, LM_API_KEY, LM_BASE_URL)
from index_meta import write_meta


def clean_latex(text: str) -> str:
    """Limpieza mínima: quita \\label y colapsa espacios. El texto LaTeX se conserva."""
    text = re.sub(r"\\label\{[^}]*\}", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def make_record(ch: dict, title: str) -> dict:
    section_title = ch.get("section_title")
    text = clean_latex(ch.get("text", ""))
    label = ch.get("label")
    head = [title,
            f"Section {ch['section']} {section_title}" if section_title else None,
            label]
    embed_text = " | ".join(h for h in head if h) + "\n" + text
    return {
        "id": ch["chunk_id"],
        "arxiv_id": ch["arxiv_id"],
        "version": ch.get("version"),
        "title": title,
        "section": ch.get("section"),
        "section_title": section_title,
        "type": ch.get("type"),
        "subtype": ch.get("subtype"),
        "label": label,
        "text": text,
        "embed_text": embed_text,
    }


def find_chunk_files(data_dir) -> list:
    """chunks_v3.json en <data>/<fuente>/<id>/ y en <data>/<id>/ (formato antiguo).

    Si un artículo está en los dos sitios, se usa solo el de la carpeta por fuente.
    """
    found = {}
    for pattern in ("*/*/chunks_v3.json", "*/chunks_v3.json"):
        for path in sorted(data_dir.glob(pattern)):
            found.setdefault(path.parent.name, path)
    return [found[name] for name in sorted(found)]


def load_records() -> list[dict]:
    records = []
    for chunks_file in find_chunk_files(DATA_DIR):
        meta_file = chunks_file.parent / "metadata.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        title = meta.get("title") or ""
        chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

        if meta.get("abstract") and chunks:
            first = chunks[0]
            records.append({
                "id": f"{first['arxiv_id']}_{first.get('version')}_article",
                "arxiv_id": first["arxiv_id"],
                "version": first.get("version"),
                "title": title,
                "section": None,
                "section_title": None,
                "type": "article",
                "subtype": None,
                "label": "Abstract",
                "text": clean_latex(meta["abstract"]),
                "embed_text": f"{title}\n{clean_latex(meta['abstract'])}",
            })

        for ch in chunks:
            if ch.get("type") in EXCLUDED_TYPES:
                continue
            if ch.get("type") == "abstract" and meta.get("abstract"):
                continue
            if not (ch.get("text") or "").strip():
                continue
            records.append(make_record(ch, title))
    return records


def embed_texts(client: OpenAI, texts: list[str]) -> np.ndarray:
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [EMBED_DOC_PREFIX + t[:EMBED_MAX_CHARS] for t in texts[i:i + EMBED_BATCH]]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(d.embedding for d in resp.data)
        done = min(i + EMBED_BATCH, len(texts))
        if (i // EMBED_BATCH) % 20 == 0 or done == len(texts):   # sin llenar la consola
            print(f"  embeddings {done}/{len(texts)}", flush=True)
    arr = np.asarray(vectors, dtype=np.float32)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)


def build_index(limit: int | None = None, dry_run: bool = False) -> None:
    records = load_records()
    if limit:
        records = records[:limit]

    by_type: dict[str, int] = {}
    for r in records:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
    print(f"Chunks a indexar: {len(records)}")
    for t, n in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"  {t}: {n}")
    if dry_run:
        return

    client = OpenAI(base_url=LM_BASE_URL, api_key=LM_API_KEY)
    vectors = embed_texts(client, [r["embed_text"] for r in records])

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    (INDEX_DIR / "records.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8")
    write_meta(INDEX_DIR, n_records=len(records), dim=int(vectors.shape[1]))
    print(f"Índice guardado en {INDEX_DIR} ({vectors.shape[0]} x {vectors.shape[1]})")
    draw_map()


def draw_map() -> None:
    """Mapa 3D del índice. Un fallo aquí no afecta al índice ya guardado."""
    try:
        import mapa       # aquí: scikit-learn y plotly solo hacen falta para el mapa
        print("Dibujando el mapa del índice (unos minutos)...", flush=True)
        path = mapa.build_map(INDEX_DIR)
        if path:
            print(f"Mapa guardado en {path}")
    except Exception as e:
        print(f"No se pudo dibujar el mapa: {type(e).__name__}: {e}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build_index(dry_run="--dry-run" in sys.argv)
