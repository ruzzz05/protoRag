"""Configuración del prototipo RAG."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Carpeta con <arxiv_id>/chunks_v3.json y metadata.json (salida de protoV3.py)
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", ROOT / "arxiv_output1"))
INDEX_DIR = HERE / "index"

# Los nombres de modelo deben coincidir con los cargados en LM Studio.
LM_BASE_URL = os.environ.get("LM_BASE_URL", "http://localhost:1234/v1")
LM_API_KEY = os.environ.get("LM_API_KEY", "lm-studio")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
LLM_MODEL = os.environ.get("LLM_MODEL", "nvidia/nemotron-3-nano-4b")

EMBED_BATCH = 32
EMBED_MAX_CHARS = 2000      # recorte del texto antes de embeber
CTX_MAX_CHARS = 1500        # recorte de cada chunk en el prompt del LLM

EXCLUDED_TYPES = {"bibliography", "heading", "frontmatter"}
