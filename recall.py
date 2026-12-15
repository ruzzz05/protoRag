"""recall@k de la búsqueda del RAG sobre preguntas con respuesta conocida.

  python recall.py [preguntas.json] [--index CARPETA] [--solo-bm25]

Fichero de preguntas (por defecto eval/preguntas.json): una lista de objetos

  {"pregunta": "...", "articulo": "2404.15159", "texto": "reduces GPU memory"}

`articulo` es el identificador del índice. `texto` es opcional: si se pone, el
fragmento recuperado tiene que contenerlo. Se busca por texto y no por número de
fragmento para que las preguntas sigan valiendo al cambiar el tamaño de chunk.
"""
import argparse
import json
import sys
from pathlib import Path

from config import INDEX_DIR

QUESTIONS_FILE = Path(__file__).resolve().parent / "eval" / "preguntas.json"
CUTS = (1, 3, 5, 10)


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def load_questions(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"No existe {path}. Formato en la cabecera de recall.py.")
    questions = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(questions, list) or not questions:
        raise SystemExit(f"{path}: debe ser una lista con al menos una pregunta.")
    for n, q in enumerate(questions, 1):
        if not (isinstance(q, dict) and q.get("pregunta") and q.get("articulo")):
            raise SystemExit(f"{path}: a la pregunta {n} le falta 'pregunta' o 'articulo'.")
    return questions


def first_rank(hits: list[dict], question: dict) -> int | None:
    """Posición (desde 1) del primer fragmento que sirve; None si no está."""
    wanted = _norm(question.get("texto") or "")
    for rank, hit in enumerate(hits, 1):
        if hit["arxiv_id"] == question["articulo"] and wanted in _norm(hit["text"]):
            return rank
    return None


def evaluate(index, questions, cuts=CUTS) -> dict:
    ranks = [first_rank(index.search(q["pregunta"], k=max(cuts)), q) for q in questions]
    total = len(questions)
    return {
        "ranks": ranks,
        "recall": {k: sum(1 for r in ranks if r and r <= k) / total for k in cuts},
        "mrr": sum(1 / r for r in ranks if r) / total,
    }


def report(questions, result) -> str:
    total = len(questions)
    lines = [f"{total} preguntas", ""]
    lines += [f"recall@{k:<3}{value:6.1%}" for k, value in result["recall"].items()]
    lines.append(f"MRR       {result['mrr']:.3f}")
    missed = [q for q, rank in zip(questions, result["ranks"]) if rank is None]
    if missed:
        lines += ["", f"No encontradas entre los {max(result['recall'])} primeros:"]
        lines += [f"  - {q['pregunta']} ({q['articulo']})" for q in missed]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("preguntas", nargs="?", default=QUESTIONS_FILE)
    p.add_argument("--index", type=Path, default=INDEX_DIR, help="índice que se evalúa")
    p.add_argument("--solo-bm25", action="store_true", help="sin embeddings (no necesita LM Studio)")
    args = p.parse_args()

    questions = load_questions(args.preguntas)
    from retrieve import Index
    index = Index(args.index)
    if args.solo_bm25:
        index.vectors = None
    unknown = sorted({q["articulo"] for q in questions} - {r["arxiv_id"] for r in index.records})
    if unknown:
        print(f"AVISO: artículos que no están en el índice: {', '.join(unknown)}", file=sys.stderr)
    mode = "BM25" if index.vectors is None else "BM25 + embeddings"
    print(f"Índice: {args.index} ({mode})")
    print(report(questions, evaluate(index, questions)))


if __name__ == "__main__":
    main()
