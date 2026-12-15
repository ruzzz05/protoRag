"""CLI del prototipo RAG.

  python rag.py index [--limit N] [--dry-run]     construye el índice (necesita LM Studio)
  python rag.py search "pregunta" [-k 6]          muestra los chunks recuperados
  python rag.py ask "pregunta" [-k 6]             recupera y responde citando [n]
  Filtros: --arxiv 2404.06528  --types theorem,proof,article
  Sin vectors.npy, search/ask usan solo BM25.
"""
import argparse
import sys

from config import CTX_MAX_CHARS, LLM_MODEL, LM_API_KEY, LM_BASE_URL

SYSTEM_PROMPT = (
    "Eres un asistente que responde preguntas sobre artículos científicos. "
    "Usa SOLO los fragmentos de contexto. Responde en el idioma de la pregunta. "
    "Cita cada afirmación con el número del fragmento, p. ej. [2]. "
    "Si la respuesta no está en el contexto, dilo explícitamente. "
    "Las fórmulas están en LaTeX; puedes reproducirlas tal cual."
)


SOURCES = {"ieee_": "IEEE", "sciencedirect_": "Science Direct", "springer_": "Springer"}


def source_id(ident: str) -> str:
    """'ieee_10.1109_X' -> 'IEEE:10.1109/X'; los de arXiv quedan 'arXiv:<id>'."""
    for prefix, name in SOURCES.items():
        if ident.startswith(prefix):
            # La carpeta cambia por "_" la barra que separa el prefijo del DOI.
            return f"{name}:{ident[len(prefix):].replace('_', '/', 1)}"
    return f"arXiv:{ident}"


def format_context(hits: list[dict]) -> str:
    blocks = []
    for n, h in enumerate(hits, 1):
        where = source_id(h["arxiv_id"])
        if h.get("section"):
            where += f" | sec. {h['section']} {h.get('section_title') or ''}".rstrip()
        where += f" | {h.get('label') or h['type']} ({h['type']})"
        blocks.append(f"[{n}] {where}\n{h['text'][:CTX_MAX_CHARS]}")
    return "\n\n".join(blocks)


def print_hits(hits: list[dict]) -> None:
    for n, h in enumerate(hits, 1):
        cos = f"{h['cos']:.4f}" if h["cos"] is not None else "n/a"
        print(f"[{n}] rrf={h['rrf']:.4f} cos={cos} {source_id(h['arxiv_id'])} "
              f"{h.get('label') or ''} ({h['type']}/{h.get('subtype')})")
        print(f"    {h['text'][:300]}")
        print()


def answer(question: str, hits: list[dict]) -> str:
    from openai import OpenAI
    client = OpenAI(base_url=LM_BASE_URL, api_key=LM_API_KEY)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Contexto:\n\n{format_context(hits)}\n\nPregunta: {question}"},
        ],
    )
    return resp.choices[0].message.content


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index")
    pi.add_argument("--limit", type=int)
    pi.add_argument("--dry-run", action="store_true")

    for name in ("search", "ask"):
        ps = sub.add_parser(name)
        ps.add_argument("question")
        ps.add_argument("-k", type=int, default=6)
        ps.add_argument("--arxiv")
        ps.add_argument("--types", help="lista separada por comas, p. ej. theorem,proof,article")

    args = p.parse_args()

    if args.cmd == "index":
        from ingest import build_index
        build_index(limit=args.limit, dry_run=args.dry_run)
        return

    from retrieve import Index
    index = Index()
    types = set(args.types.split(",")) if args.types else None
    hits = index.search(args.question, k=args.k, arxiv=args.arxiv, types=types)
    if not hits:
        print("Sin resultados.")
        return

    if args.cmd == "search":
        print_hits(hits)
    else:
        print(answer(args.question, hits))
        print("\nFuentes:")
        for n, h in enumerate(hits, 1):
            print(f"  [{n}] {source_id(h['arxiv_id'])} {h.get('label') or h['type']}")


if __name__ == "__main__":
    main()
