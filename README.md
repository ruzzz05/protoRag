# protoRag — RAG sobre artículos de arXiv

Pregunta sobre un conjunto de artículos y recibe una respuesta con citas `[n]`. Recupera fragmentos con búsqueda híbrida (BM25 + embeddings) y un LLM local responde usando solo esos fragmentos.

Todo corre en local con **LM Studio**. No se usa ninguna API externa.

Este repositorio incluye también `protoV3.py`, que busca y descarga los artículos y los trocea en chunks. Es el mismo script del módulo independiente [protoV3](https://github.com/ruzzz05/protoV3), copiado aquí para que protoRag funcione solo.

## Contenido

```
protoRag/
├── README.md
├── requirements.txt
├── protoV3.py          búsqueda, descarga y chunking de artículos (genera outputs/)
├── resultados.py       resultados y resumen de cada búsqueda (usado por protoV3.py)
├── zotero_local.py     envío a Zotero (usado por protoV3.py --zotero)
├── registro.py         artículos ya revisados, para repartir una búsqueda en sesiones
├── pdfs.py             busca por vías permitidas los PDF que falten
├── busqueda.json       parámetros de la búsqueda de protoV3.py
├── contextos/          criterios de relevancia para el LLM
├── config.py           rutas, URL de LM Studio, modelos y prefijos
├── ingest.py           construye el índice
├── index_meta.py       guarda y comprueba qué modelo creó el índice
├── retrieve.py         búsqueda híbrida BM25 + coseno con fusión RRF
├── rag.py              línea de comandos
├── visualizar_embeddings.py
├── tests/              pruebas sin LM Studio
├── outputs/      la crea protoV3.py (no está en el repo)
└── index/              la crea `rag.py index` (no está en el repo)
    ├── records.json    chunks indexados
    ├── vectors.npy     un vector por chunk
    └── meta.json       modelo y prefijos con los que se creó
```

El índice no se incluye en el repositorio: hay que construirlo (ver Paso 5).

## Requisitos

- Python 3.11 o superior (probado con 3.13).
- LM Studio: https://lmstudio.ai
- Unos 5 GB de disco libres para los modelos.
- Internet solo para descargar los modelos y para `protoV3.py` (arXiv y, con clave de API, Science Direct, IEEE y Springer).

## Paso 1 — Descargar los modelos en LM Studio

En LM Studio, pestaña **Discover**:

| Uso | Buscar | Modelo exacto | Tamaño aprox. |
|---|---|---|---|
| LLM (respuestas y filtro de relevancia) | `NVIDIA-Nemotron-3-Nano-4B-GGUF` | `lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF`, cuantización **Q4_K_M** | 2.7 GB |
| Embeddings (búsqueda) | `nomic-embed-text-v1.5` | `nomic-ai/nomic-embed-text-v1.5-GGUF`, cuantización **Q4_K_M** | 81 MB |

## Paso 2 — Cargar los modelos y arrancar el servidor

1. En LM Studio ve a **Developer** (o **Local Server**).
2. Carga los dos modelos a la vez.
3. Arranca el servidor en `http://localhost:1234/v1` y déjalo abierto.
4. Comprueba los identificadores en `http://localhost:1234/v1/models`. Deben aparecer `text-embedding-nomic-embed-text-v1.5` y `nvidia/nemotron-3-nano-4b`. Si son otros, define las variables del Paso 4.

## Paso 3 — Instalar dependencias

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell bloquea la activación, usa `.venv\Scripts\activate.bat` desde `cmd`, o ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Paso 4 — Configuración (opcional)

Con los modelos recomendados no hace falta configurar nada. `config.py` lee estas variables de entorno:

| Variable | Valor por defecto |
|---|---|
| `LM_BASE_URL` | `http://localhost:1234/v1` |
| `LM_API_KEY` | `lm-studio` |
| `EMBED_MODEL` | `text-embedding-nomic-embed-text-v1.5` |
| `LLM_MODEL` | `nvidia/nemotron-3-nano-4b` |
| `EMBED_DOC_PREFIX` | `search_document: ` |
| `EMBED_QUERY_PREFIX` | `search_query: ` |
| `RAG_DATA_DIR` | `outputs` junto a `config.py`; si no existe, `outputs` de la carpeta superior |

Los prefijos son necesarios para `nomic-embed-text-v1.5`: se antepone `search_document: ` a cada texto que se indexa y `search_query: ` a cada pregunta. Con otro modelo de embeddings, déjalos vacíos y reindexa:

```powershell
$env:EMBED_MODEL = "otro-modelo"
$env:EMBED_DOC_PREFIX = ""
$env:EMBED_QUERY_PREFIX = ""
python rag.py index
```

Ejemplo para otro nombre de LLM (solo la sesión actual):

```powershell
$env:LLM_MODEL = "nombre-que-muestre-lm-studio"
```

### Control de modelo del índice

`rag.py index` guarda en `index/meta.json` el modelo de embeddings y los prefijos usados. Al buscar, protoRag lo compara con la configuración actual:

- **Modelo distinto:** avisa y desactiva la búsqueda densa (solo BM25), porque los vectores no son comparables.
- **Prefijos distintos, o índice sin `meta.json`:** avisa de que la calidad baja y hay que reindexar.
- **`vectors.npy` y `records.json` con distinto número de filas:** error, el índice está corrupto.

## Paso 5 — Obtener artículos y construir el índice

### Buscar y descargar artículos

```powershell
python protoV3.py        # parámetros en busqueda.json; un menú pregunta las fuentes
```

Escribe `outputs\<fuente>\<id>\` (`metadata.json`, `chunks_v3.json`, PDF) y el resumen de la búsqueda en `outputs\busquedas\`. El tema que cuenta como relevante lo define `RESEARCH_CONTEXT` en `protoV3.py`, o `--context` / `--context-file`. Detalles y fuentes adicionales (Science Direct, IEEE, Springer): README de [protoV3](https://github.com/ruzzz05/protoV3). Para ejecutarlo en esta carpeta, usa la copia de `protoV3.py` que hay aquí.

### Construir el índice

```powershell
python rag.py index --dry-run   # cuenta los chunks sin llamar a LM Studio
python rag.py index             # calcula embeddings y escribe index/
```

`index` necesita LM Studio con el modelo de embeddings cargado. Hay que repetirlo si cambian los datos, el modelo o los prefijos.

## Uso

```powershell
python rag.py search "what is the erasure channel" -k 6
python rag.py ask "¿Qué es un código convolucional sobre Z4?" -k 6
python rag.py ask "..." --arxiv 2302.08644
python rag.py ask "..." --types math_result,proof,article
```

- `search` muestra los `k` chunks más relevantes con puntuación RRF y coseno.
- `ask` pasa esos chunks al LLM y responde citando `[1]`, `[2]`…; al final lista las fuentes.
- Tipos de chunk: `paragraph`, `math_result` (teoremas, lemas, definiciones), `equation`, `proof`, `figure`, `list`, `table`, `algorithm`, `code`, `abstract` y `article` (título + abstract de cada paper).

## Cómo funciona

1. **Ingesta (`ingest.py`).** Lee `chunks_v3.json` y `metadata.json` de `outputs\<fuente>\<id>\` y del formato antiguo `outputs\<id>\` (si un artículo está en los dos, usa el primero). Excluye bibliografía, headings y frontmatter. Añade un chunk `article` por artículo. Cada chunk se embebe como `search_document: ` + título + sección + etiqueta + texto, normalizado, y se guarda en `vectors.npy`. Escribe `meta.json`.
2. **Recuperación (`retrieve.py`).** Comprueba `meta.json`. Dos rankings: BM25 propio y similitud coseno con el embedding de `search_query: ` + pregunta, fusionados con RRF (k=60). Sin `vectors.npy`, solo BM25.
3. **Respuesta (`rag.py`).** Los chunks pasan al LLM con instrucciones de usar solo el contexto, citar `[n]` y decir cuándo la respuesta no está. Temperatura 0.1.

## Pruebas

```powershell
python -m unittest discover -s tests -v
```

No necesitan LM Studio.

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `Connection refused` | El servidor de LM Studio no está en marcha | Paso 2 |
| Error 404 o `model not found` | Identificador distinto | Mira `http://localhost:1234/v1/models` y define `LLM_MODEL` o `EMBED_MODEL` |
| `AVISO: ... no tiene meta.json` o prefijos distintos | Índice creado antes de los prefijos o con otra configuración | `python rag.py index` |
| `AVISO: ... Búsqueda densa desactivada` | Modelo de embeddings distinto del del índice | Reindexa o vuelve al modelo original |
| `Sin resultados.` | La consulta no comparte términos con el índice | Reformula la pregunta |
| La primera respuesta tarda | Carga del modelo en memoria | Es normal |

## Limitaciones conocidas

- LaTeX crudo: las macros `\newcommand` no se expanden.
- Chunking de longitud fija (4000 caracteres), sin solape.
- Sin reranker ni evaluación automática de calidad.
- Solo los artículos de arXiv tienen chunks; los de otras fuentes de `protoV3` no entran en el índice.

## Licencia

[PolyForm Noncommercial 1.0.0](LICENSE): uso, copia y modificación libres para fines no comerciales. Uso comercial no permitido.
