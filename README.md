# RAG sobre artículos arXiv — paquete completo

Este paquete hace dos cosas:

1. **Buscar y descargar artículos de arXiv** (`protoV3.py`). Filtra los relevantes con un LLM local, descarga PDF y código LaTeX, y trocea el LaTeX en chunks.
2. **Preguntar sobre esos artículos** (`protoRag/`). Recupera fragmentos con búsqueda híbrida (BM25 + embeddings) y un LLM local responde citando `[n]`.

Todo corre en local con **LM Studio**. No se usa ninguna API externa.

## Contenido

```
RAG_completo/
├── README.md              ← este archivo
├── requirements.txt       ← dependencias de Python
├── protoV3.py             ← búsqueda y descarga de arXiv + troceado en chunks
├── protoRag/              ← RAG
│   ├── config.py          ← rutas, URL de LM Studio y nombres de modelo
│   ├── ingest.py          ← construye el índice
│   ├── retrieve.py        ← búsqueda híbrida BM25 + coseno con fusión RRF
│   ├── rag.py             ← interfaz de línea de comandos
│   └── index/
│       ├── records.json   ← chunks indexados
│       └── vectors.npy    ← embeddings, un vector por chunk
└── arxiv_output1/         ← no incluida en el repo: la genera protoV3.py (ver Parte A)
    └── <arxiv_id>_<version>/
        ├── chunks_v3.json
        └── metadata.json
```

El índice ya viene construido, así que para hacer preguntas **no hace falta reindexar**. Los artículos no se incluyen en el repositorio: para reindexar o añadir artículos, ejecuta antes `protoV3.py` (Parte A).

## Requisitos

- Windows 10/11 (los comandos son de PowerShell; en otro sistema cambian solo las rutas y la activación del entorno).
- Python 3.11 o superior (probado con 3.13).
- LM Studio: https://lmstudio.ai
- Unos 5 GB de disco libres para los modelos.
- Internet solo para descargar los modelos y para `protoV3.py` (arxiv.org).

## Paso 1 — Descargar los modelos en LM Studio

Abre LM Studio, ve a la pestaña **Discover** (lupa) y descarga estos dos modelos:

| Uso | Buscar | Modelo exacto | Tamaño aprox. |
|---|---|---|---|
| LLM (respuestas y filtro de relevancia) | `NVIDIA-Nemotron-3-Nano-4B-GGUF` | `lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF`, cuantización **Q4_K_M** | 2.7 GB |
| Embeddings (búsqueda) | `nomic-embed-text-v1.5` | `nomic-ai/nomic-embed-text-v1.5-GGUF`, cuantización **Q4_K_M** | 81 MB |

Recomendado: usar estos dos modelos. El índice incluido se generó con el de embeddings `nomic-embed-text-v1.5`.

## Paso 2 — Cargar los modelos y arrancar el servidor

1. En LM Studio ve a **Developer** (o **Local Server**).
2. Carga los dos modelos a la vez.
3. Arranca el servidor. Debe escuchar en `http://localhost:1234/v1` (puerto por defecto) y dejarse abierto mientras se usa el paquete.
4. Comprueba los identificadores abriendo `http://localhost:1234/v1/models` en el navegador. Deben aparecer:
   - `text-embedding-nomic-embed-text-v1.5`
   - `nvidia/nemotron-3-nano-4b`

   Si LM Studio muestra otros nombres, define las variables del paso 4 con esos nombres.

## Paso 3 — Instalar dependencias de Python

Desde la carpeta `RAG_completo`:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell bloquea la activación, usa `.venv\Scripts\activate.bat` desde `cmd`, o ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Paso 4 — Configuración (opcional)

Con los modelos recomendados no hace falta configurar nada. `protoRag\config.py` lee estas variables de entorno:

| Variable | Valor por defecto |
|---|---|
| `LM_BASE_URL` | `http://localhost:1234/v1` |
| `LM_API_KEY` | `lm-studio` |
| `EMBED_MODEL` | `text-embedding-nomic-embed-text-v1.5` |
| `LLM_MODEL` | `nvidia/nemotron-3-nano-4b` |
| `RAG_DATA_DIR` | `arxiv_output1` de esta carpeta |

Ejemplo en PowerShell (solo la sesión actual):

```powershell
$env:LLM_MODEL = "nombre-que-muestre-lm-studio"
```

**Importante:** si cambias el modelo de embeddings, el índice incluido deja de ser válido y hay que reindexar (ver “Reconstruir el índice”).

## Parte A — Buscar y descargar artículos (protoV3)

Busca en arXiv, usa el LLM para decidir cuáles son relevantes, descarga los relevantes y genera sus chunks en `arxiv_output1\`.

Antes de ejecutar, edita en `protoV3.py` la función `main()`:

```python
selected_category = "ALL"
keywords = ["convolutional codes", "erasure"]   # cambia por tu tema
search_field = "abs"
max_results = 100
```

Y el texto `RESEARCH_CONTEXT` (cerca del inicio del archivo), que describe qué artículos son relevantes para el LLM.

Ejecución desde `RAG_completo`, con el entorno activado:

```powershell
python protoV3.py                          # búsqueda, filtro LLM, descarga y chunking
python protoV3.py --rechunk                # regenera chunks sin LLM ni descargas
```

Los resultados se escriben en `arxiv_output1\` de esta misma carpeta, que es donde los lee el RAG. Para incorporar artículos nuevos al RAG, después de `protoV3.py` hay que reindexar.

## Parte B — Preguntar sobre los artículos (RAG)

Todos los comandos se ejecutan desde `RAG_completo\protoRag`, con el entorno activado:

```powershell
cd protoRag
..\.venv\Scripts\activate
```

### Ver los chunks recuperados

```powershell
python rag.py search "what is the erasure channel" -k 6
```

Muestra los `k` chunks más relevantes con su puntuación RRF y coseno.

### Hacer una pregunta

```powershell
python rag.py ask "¿Qué es un código convolucional sobre Z4?" -k 6
```

La respuesta cita los fragmentos como `[1]`, `[2]`… Al final se listan las fuentes.

### Filtrar por artículo o por tipo de bloque

```powershell
python rag.py ask "..." --arxiv 2302.08644
python rag.py ask "..." --types math_result,proof,article
```

Tipos presentes en el índice actual (1499 chunks): `paragraph` (770), `math_result` (362: teoremas, lemas, definiciones), `equation` (256), `proof` (53), `figure` (21), `list` (15), `table` (4), `algorithm` (2), `code` (2), `abstract` y `article` (título + abstract de cada paper).

### Reconstruir el índice

Solo si cambian los datos (`arxiv_output1\`) o el modelo de embeddings:

```powershell
python rag.py index --dry-run   # cuenta los chunks sin llamar a LM Studio
python rag.py index             # calcula embeddings y reescribe protoRag\index\
```

`index` necesita LM Studio con el modelo de embeddings cargado.

## Cómo funciona

1. **Ingesta (`ingest.py`).** Lee `arxiv_output1\*\chunks_v3.json` y `metadata.json`. Excluye bibliografía, headings y frontmatter. Añade un chunk `article` por artículo (título + abstract). Cada chunk se embebe como título + sección + etiqueta + texto, normalizado, y se guarda en `vectors.npy`.
2. **Recuperación (`retrieve.py`).** Dos rankings: BM25 propio (sin dependencias) y similitud coseno con el embedding de la pregunta, fusionados con RRF (k=60). Sin `vectors.npy`, solo BM25.
3. **Respuesta (`rag.py`).** Los chunks se pasan al LLM con instrucciones de usar solo el contexto, citar `[n]` y decir cuando la respuesta no está en el contexto. Temperatura 0.1.

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `Connection refused` | El servidor de LM Studio no está en marcha | Paso 2: arranca el servidor en el puerto 1234 |
| Error 404 o `model not found` | Identificador distinto | Mira `http://localhost:1234/v1/models` y define `LLM_MODEL` o `EMBED_MODEL` |
| Resultados incoherentes | Modelo de embeddings distinto al del índice | Usa `nomic-embed-text-v1.5` o reindexa |
| `Sin resultados.` | La consulta no comparte términos con el índice | Reformula la pregunta |
| La primera respuesta tarda | Carga del modelo en memoria | Es normal |

## Limitaciones conocidas

- LaTeX crudo: las macros `\newcommand` no se expanden.
- Chunking de longitud fija (4000 caracteres), sin solape.
- Sin reranker ni evaluación automática de calidad.
- `1010.4548v2` no tiene chunks (solo PDF y metadata), así que no entra al índice.

## Licencia

[PolyForm Noncommercial 1.0.0](LICENSE): uso, copia y modificación libres para fines no comerciales. Uso comercial no permitido.
