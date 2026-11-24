"""Metadatos del índice: qué modelo y qué prefijos lo crearon.

Si se busca con un modelo de embeddings distinto del que creó el índice, los
vectores no son comparables y los resultados no tienen sentido. build_index guarda
meta.json junto al índice y Index lo comprueba al cargarse.
"""
import json
from datetime import datetime
from pathlib import Path

from config import EMBED_DOC_PREFIX, EMBED_MODEL, EMBED_QUERY_PREFIX

META_FILE = "meta.json"


def write_meta(index_dir: Path, n_records: int, dim: int) -> None:
    meta = {
        "embed_model": EMBED_MODEL,
        "doc_prefix": EMBED_DOC_PREFIX,
        "query_prefix": EMBED_QUERY_PREFIX,
        "n_records": n_records,
        "dim": dim,
        "built_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (index_dir / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def check_meta(index_dir: Path, n_records: int, n_vectors: int | None):
    """Devuelve (avisos, busqueda_densa_valida).

    Lanza ValueError si vectors.npy y records.json tienen distinto número de filas.
    """
    if n_vectors is None:
        return [], False
    if n_vectors != n_records:
        raise ValueError(
            f"vectors.npy tiene {n_vectors} filas y records.json {n_records} registros. "
            "El índice está corrupto: reindexa con 'python rag.py index'.")

    path = index_dir / META_FILE
    if not path.exists():
        return [f"El índice no tiene {META_FILE} (se creó antes del control de modelo y "
                "de los prefijos de tarea). Reindexa con 'python rag.py index'."], True

    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("embed_model") != EMBED_MODEL:
        return [f"El índice se creó con el modelo '{meta.get('embed_model')}' pero "
                f"EMBED_MODEL es '{EMBED_MODEL}'. Búsqueda densa desactivada (solo BM25). "
                "Reindexa o vuelve a usar el modelo original."], False

    warnings = []
    if (meta.get("doc_prefix"), meta.get("query_prefix")) != (EMBED_DOC_PREFIX, EMBED_QUERY_PREFIX):
        warnings.append("Los prefijos de tarea actuales no coinciden con los del índice. "
                        "La calidad de la búsqueda baja. Reindexa con 'python rag.py index'.")
    return warnings, True
