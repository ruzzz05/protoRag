# protoRag — RAG sobre artículos científicos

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
├── pdf_chunks.py       genera chunks desde el PDF cuando no hay LaTeX
├── automatico.py       pasos tras la búsqueda: PDF a mano, chunks desde PDF e índice
├── mapa.py             mapa 3D del índice (index/mapa.html)
├── citas.py            número de citas de los artículos relevantes (OpenAlex)
├── citas_html.py       página con gráficos y tabla de las citas (outputs/citas.html)
├── calidad.py          filtro de calidad: cuartil JCR de las revistas y rango ICORE de los congresos
├── panel.py            una sola página (outputs/panel.html) con citas, calidad y mapa del índice
├── recall.py           mide si la búsqueda encuentra lo esperado (recall@k)
├── index_meta.py       guarda y comprueba qué modelo creó el índice
├── retrieve.py         búsqueda híbrida BM25 + coseno con fusión RRF
├── rag.py              línea de comandos
├── tests/              pruebas de protoRag y protoV3, sin red ni LM Studio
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

## Guía rápida: de la búsqueda a las preguntas

Antes: LM Studio con el servidor en marcha, los tres modelos descargados (`nvidia/nemotron-3-nano-4b`, `text-embedding-nomic-embed-text-v1.5` y GLM-OCR) y, para guardar en Zotero, Zotero abierto.

**1. Buscar.** Un solo comando, desde esta carpeta:

```powershell
python protoV3.py
```

Hace solo:

| Paso | Qué pasa |
|---|---|
| Búsqueda y filtro | Consulta las fuentes y evalúa con el LLM lo que no estuviera revisado |
| Descarga | PDF abiertos y, en arXiv, LaTeX y sus chunks |
| PDF puestos a mano | Recoge los de `outputs\descargas\` y los coloca en su artículo |
| Chunks desde PDF | Cambia `nemotron` por GLM-OCR, genera los que falten y vuelve a cargar `nemotron` |
| Índice | Lo rehace si hay chunks nuevos (más de un cuarto de hora con unos 200 artículos) |

**2. Añadir los PDF cerrados (a mano).** No se pueden descargar automáticamente.

1. Abre `pdf_pendientes.md`, dentro de la carpeta de la búsqueda en `outputs\busquedas\`.
2. Descarga cada PDF desde su enlace con tu acceso.
3. Déjalos en `outputs\descargas\`, con cualquier nombre. De Springer, descarga el capítulo, no el libro entero (el libro no se reconoce).
4. Ejecuta:

```powershell
python automatico.py --zotero
```

Los reconoce por DOI o título, los mueve a su carpeta, los envía a Zotero, genera sus chunks y rehace el índice. Los que no reconozca se quedan en `descargas\`. Un PDF de una sola página se ignora (suele ser la vista previa).

**3. Preguntar:**

```powershell
python rag.py ask "tu pregunta"
```

- `python protoV3.py --no-rag` busca sin hacer los chunks desde PDF ni el índice.
- Generar chunks desde PDF carga mucho el equipo: portátil enchufado, ventilado y con el trabajo guardado.
- Si algo falla (GLM-OCR sin descargar, LM Studio parado), la búsqueda queda guardada, se explica el motivo y se puede repetir con `python automatico.py`.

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
| `OCR_MODEL` | `glm-ocr` |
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

### Chunks desde PDF (artículos sin LaTeX)

```powershell
python pdf_chunks.py                # todos los que tienen PDF y no tienen chunks
python pdf_chunks.py --limit 5      # solo 5, para probar
python pdf_chunks.py <carpeta>      # uno concreto, por el nombre de su carpeta
python pdf_chunks.py --separar      # en los ya hechos, saca de la ecuación el texto que se le pegó detrás
```

PyMuPDF4LLM saca los bloques de cada página y se trocean con el mismo constructor que el LaTeX. GLM-OCR convierte las fórmulas a LaTeX y lee las páginas escaneadas.

- Necesita LM Studio con el servidor en marcha y **GLM-OCR**: ficheros `GLM-OCR-Q8_0.gguf` y `mmproj-GLM-OCR-Q8_0.gguf` de [ggml-org/GLM-OCR-GGUF](https://huggingface.co/ggml-org/GLM-OCR-GGUF) (unos 1,4 GB). Con 4 GB de memoria gráfica no caben a la vez que el LLM: descarga `nemotron` de memoria antes y vuelve a cargarlo después. Desde la terminal:

```powershell
lms unload nvidia/nemotron-3-nano-4b
lms load glm-ocr --context-length 8192 --identifier glm-ocr
```

- `--no-ocr` funciona sin GLM-OCR: las fórmulas quedan como texto ilegible y no se leen escaneos.
- Escribe `chunks_v3.json` en la carpeta del artículo, con `"source_format": "pdf"`. Nunca sobrescribe los chunks de LaTeX; `--force` rehace solo los generados desde PDF.
- Se puede interrumpir con `Ctrl+C` y volver a ejecutar: sigue con los que faltan.
- Tarda entre medio minuto y un minuto por artículo, más si está escaneado.
- Los campos `refs`, `cites` y `labels` quedan vacíos.
- PyMuPDF4LLM tiene licencia AGPL-3.0; revísala antes de distribuir protoRag con esta función.

### Construir el índice

```powershell
python rag.py index --dry-run   # cuenta los chunks sin llamar a LM Studio
python rag.py index             # calcula embeddings y escribe index/
```

`index` necesita LM Studio con el modelo de embeddings cargado. Hay que repetirlo si cambian los datos, el modelo o los prefijos.

## Uso

Una vez por sesión, arrancar el servidor y ver qué modelos hay cargados:

```powershell
lms server start
lms ps
```

Deben estar `nvidia/nemotron-3-nano-4b` y `text-embedding-nomic-embed-text-v1.5`. Cargar solo el que falte (cargar uno ya cargado crea una segunda copia):

```powershell
lms load nvidia/nemotron-3-nano-4b --context-length 8192
lms load text-embedding-nomic-embed-text-v1.5
```

Desde esta carpeta, con el entorno activado:

```powershell
python rag.py search "load balancing loss in mixture of experts" -k 6
python rag.py ask "How does MixLoRA keep the load balanced across experts?" -k 6
python rag.py ask "What is the main contribution?" --arxiv 2404.15159
python rag.py search "LoRA router" --types equation,article
```

- `search` muestra los `k` chunks más relevantes con puntuación RRF y coseno.
- `ask` pasa esos chunks al LLM y responde citando `[1]`, `[2]`…; al final lista las fuentes.
- Tipos de chunk: `paragraph`, `math_result` (teoremas, lemas, definiciones), `equation`, `proof`, `figure`, `list`, `table`, `algorithm`, `code`, `abstract` y `article` (título + abstract de cada paper).
- `--arxiv` filtra por el identificador de un artículo; para los de otras fuentes es el nombre de su carpeta. La salida antepone `arxiv:` a todos, aunque sean de Springer o IEEE.

### Cómo comprobar si responde bien

1. Preguntar en inglés: los artículos están en inglés.
2. Usar preguntas cuya respuesta se conozca de un artículo concreto.
3. Mirar en «Fuentes» si aparece ese artículo.
4. Abrir su PDF y comprobar que la cita dice lo que afirma la respuesta. El modelo es pequeño y puede equivocarse o mezclar artículos.
5. Preguntar algo que no esté en los artículos: debería decir que la respuesta no está.

Las preguntas buenas, con su artículo esperado, sirven para la evaluación pendiente.

## Mapa del índice

Cada `python rag.py index` termina dibujando `index/mapa.html`. Para abrirlo, doble clic, o:

```powershell
start index\mapa.html
```

- Cada punto es un fragmento; los que están cerca hablan de cosas parecidas. Los rombos blancos son los resúmenes de los artículos.
- Colores por tema (agrupado automáticamente, con tres palabras características), por fuente o por tipo.
- Se puede girar, acercar, buscar un artículo por su título y hacer clic en un punto para leerlo.
- Funciona sin conexión. Contiene texto de los artículos: no publicarlo.
- Tarda unos minutos. Para rehacer solo el mapa: `python mapa.py`.

## Citas de OpenAlex

```powershell
python citas.py
```

Escribe `outputs\citas.csv` ordenado por citas y la página `outputs\citas.html` (doble clic para abrirla: gráficos por citas y por fuente, los 10 más citados y una tabla que se ordena y se filtra; funciona sin conexión). Para rehacer solo la página: `python citas_html.py`. Busca por DOI y por título (para encontrar la versión publicada de un preprint). Sin clave, OpenAlex frena las búsquedas por título: el programa reintenta y, si aun así quedan, la columna `titulo_comprobado` dice `no`; al volver a ejecutarlo sigue por esos. Para recalcular todo, borrar `citas.csv`. Conviene una clave gratuita de [openalex.org](https://openalex.org/settings/api) en `.env` (`OPENALEX_API_KEY`).

## Filtro de calidad (JCR e ICORE) y panel

```powershell
python calidad.py     # outputs\calidad.csv
python panel.py       # outputs\panel.html
```

`calidad.py` toma los artículos publicados de `citas.csv` (los preprints sin versión publicada no entran), mira en OpenAlex si el origen es revista, congreso o colección de libros, y decide: pasan las revistas **Q1 y Q2** de JCR y los congresos **A\* y A** de ICORE; lo que no se puede decidir queda como «revisar». Necesita en `outputs\`, sin subirlos a GitHub: `jcr_revistas.csv` (columnas `revista_jcr;issn;eissn;categoria;edicion;jif_2025;cuartil`, sacado del filtro por ISSN de [JCR](https://jcr.clarivate.com/jcr/browse-journals), que admite hasta 600 ISSN) e `icore2026.csv` (export oficial de [CORE](https://portal.core.edu.au/conf-ranks/), edición ICORE2026); opcional, `scimagojr 2025.csv` (el «Download data» de [Scimago](https://www.scimagojr.com/journalrank.php)), que decide las revistas que JCR no tiene o no puntúa todavía. En esa lista las actas de congreso no traen cuartil, así que a los congresos solo les sirve para saber si figuran. El cuartil que da JCR para una revista con varias categorías es el mejor.

`panel.py` junta en `outputs\panel.html` tres pestañas: citas, calidad y el mapa 3D de `index\mapa.html`. El mapa va enlazado por ruta, así que el panel debe quedarse en `outputs\`. Contiene principios de fragmentos de artículos: no publicarlo.

## Medir la búsqueda (recall@k)

```powershell
python recall.py
```

Lee `eval/preguntas.json` (todavía hay que crearlo), una lista así:

```json
[{"pregunta": "How many LoRA modules does LoRALib include?",
  "articulo": "springer_10.1007_978-981-92-8125-1_11",
  "texto": "680 LoRA modules"}]
```

`texto` es opcional y debe aparecer en el fragmento recuperado. Muestra recall@1, @3, @5, @10, MRR y las preguntas que fallan. Con `--index <carpeta>` evalúa otro índice y con `--solo-bm25` no necesita LM Studio.

## Cómo funciona

1. **Ingesta (`ingest.py`).** Lee `chunks_v3.json` y `metadata.json` de `outputs\<fuente>\<id>\` y del formato antiguo `outputs\<id>\` (si un artículo está en los dos, usa el primero). Excluye bibliografía, headings y frontmatter. Añade un chunk `article` por artículo. Cada chunk se embebe como `search_document: ` + título + sección + etiqueta + texto, normalizado, y se guarda en `vectors.npy`. Escribe `meta.json`.
2. **Recuperación (`retrieve.py`).** Comprueba `meta.json`. Dos rankings: BM25 propio y similitud coseno con el embedding de `search_query: ` + pregunta, fusionados con RRF (k=60). Sin `vectors.npy`, solo BM25.
3. **Respuesta (`rag.py`).** Los chunks pasan al LLM con instrucciones de usar solo el contexto, citar `[n]` y decir cuándo la respuesta no está. Temperatura 0.1.

## Pruebas

```powershell
python -m unittest discover -s tests -v
```

No necesitan LM Studio, red ni claves.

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
- Solo arXiv da chunks desde LaTeX; los demás artículos entran en el índice si se generan con `pdf_chunks.py`, con menos precisión en secciones, teoremas y fórmulas.

## Licencia

[PolyForm Noncommercial 1.0.0](LICENSE): uso, copia y modificación libres para fines no comerciales. Uso comercial no permitido.
