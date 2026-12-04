"""Configuración del prototipo RAG."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def _default_data_dir() -> Path:
    """outputs junto a este módulo si existe; si no, en la carpeta superior."""
    for candidate in (HERE / "outputs", ROOT / "outputs"):
        if candidate.exists():
            return candidate
    return HERE / "outputs"


# Carpeta con <arxiv_id>/chunks_v3.json y metadata.json (salida de protoV3.py)
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", _default_data_dir()))
INDEX_DIR = HERE / "index"

# Los nombres de modelo deben coincidir con los cargados en LM Studio.
LM_BASE_URL = os.environ.get("LM_BASE_URL", "http://localhost:1234/v1")
LM_API_KEY = os.environ.get("LM_API_KEY", "lm-studio")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
LLM_MODEL = os.environ.get("LLM_MODEL", "nvidia/nemotron-3-nano-4b")
# Modelo que lee fórmulas y páginas escaneadas en pdf_chunks.py.
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")

# nomic-embed-text-v1.5 necesita un prefijo según la tarea: "search_document: " para
# los textos que se indexan y "search_query: " para las preguntas. Con otro modelo de
# embeddings, dejarlos vacíos (EMBED_DOC_PREFIX= y EMBED_QUERY_PREFIX=) y reindexar.
EMBED_DOC_PREFIX = os.environ.get("EMBED_DOC_PREFIX", "search_document: ")
EMBED_QUERY_PREFIX = os.environ.get("EMBED_QUERY_PREFIX", "search_query: ")

EMBED_BATCH = 32
EMBED_MAX_CHARS = 2000      # recorte del texto antes de embeber
CTX_MAX_CHARS = 1500        # recorte de cada chunk en el prompt del LLM

EXCLUDED_TYPES = {"bibliography", "heading", "frontmatter"}
