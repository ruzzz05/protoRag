"""Mapa 3D del índice: cada punto es un fragmento; los cercanos hablan de lo mismo.

Escribe index/mapa.html, un único fichero que se abre en el navegador sin conexión.
ingest.build_index lo genera al terminar; a mano: python mapa.py

Cómo se hace: PCA de los vectores a 50 dimensiones, t-SNE a 3 y, aparte, k-means para
agrupar por temas, con tres palabras características por grupo.
El fichero contiene principios de fragmentos de los artículos: no publicarlo.
"""
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from config import INDEX_DIR

MAP_FILE = "mapa.html"
SOURCES = ["arXiv", "Science Direct", "IEEE", "Springer"]
PREFIXES = {"sciencedirect_": 1, "ieee_": 2, "springer_": 3}
MAX_TOPICS = 9
SNIPPET = 160
# Palabras que están en casi todos los artículos y no distinguen un tema.
GENERIC = """model models paper proposed propose method methods approach results result
table fig figure section using used use based show shows shown different also however
performance work study task tasks data set number each two one three first second new
our we can may more than other such which these their between large language llm llms
experts expert mixture moe""".split()


def _source(ident):
    return next((i for prefix, i in PREFIXES.items() if ident.startswith(prefix)), 0)


def _plain(text):
    """Texto sin órdenes de LaTeX ni marcas, en una línea."""
    text = re.sub(r"\\(begin|end)\{[^}]*\}|\\[A-Za-z]+\*?|[{}$\\|*_#]", " ", text or "")
    return " ".join(text.split())


def _reduce(vectors, dims):
    from sklearn.decomposition import PCA

    dims = min(dims, *vectors.shape)
    return PCA(n_components=dims, random_state=0).fit_transform(vectors)


def project(base):
    """Coordenadas 3D, escaladas a [-100, 100]."""
    n = len(base)
    if n >= 10:
        from sklearn.manifold import TSNE

        points = TSNE(n_components=3, perplexity=min(35, (n - 1) / 3), init="pca",
                      random_state=0, max_iter=750).fit_transform(base)
    else:
        points = np.zeros((n, 3))
        points[:, :min(3, base.shape[1])] = base[:, :3]
    points = points - points.mean(axis=0)
    return points * (100 / (np.abs(points).max() or 1))


def _name(words, scores, spread, enough):
    """Tres palabras: primero las que aparecen en bastantes artículos del grupo."""
    order = np.argsort(scores)[::-1][:40]
    ranked = [j for j in order if spread(j) >= enough] + [j for j in order if spread(j) > 1]
    chosen = []
    for j in ranked:
        word = words[j]
        if all(word.rstrip("s") != other.rstrip("s") for other in chosen):
            chosen.append(word)
        if len(chosen) == 3:
            break
    return " · ".join(chosen)


def topics(base, texts, ids):
    """(grupo de cada fragmento, nombre de cada grupo)."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    n = len(texts)
    k = max(1, min(MAX_TOPICS, n // 20))
    labels = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(base)
    ids = np.array(ids)
    names = []
    try:
        vectorizer = CountVectorizer(
            stop_words=list(ENGLISH_STOP_WORDS | set(GENERIC)), binary=True, max_features=6000,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{3,}\b", min_df=max(1, min(20, n // 100)))
        presence = vectorizer.fit_transform(texts).tocsc()
        words = vectorizer.get_feature_names_out()
        overall = np.asarray(presence.mean(axis=0)).ravel()
        for group in range(k):
            mine = labels == group
            share = np.asarray(presence[mine].mean(axis=0)).ravel()
            # Frecuente en el grupo y mucho más que en el conjunto.
            scores = share * np.log(share / (overall + 1e-12) + 1e-9)
            articles = ids[mine]
            spread = lambda j: len(set(articles[presence[:, [j]].toarray().ravel()[mine] > 0]))
            names.append(_name(words, scores, spread, 0.35 * len(set(articles)))
                         or f"Grupo {group + 1}")
    except ValueError:                       # sin palabras que contar
        names = [f"Grupo {i + 1}" for i in range(k)]
    order = np.argsort(-np.bincount(labels, minlength=k))     # el mayor primero
    rank = {int(old): new for new, old in enumerate(order)}
    return [rank[int(x)] for x in labels], [names[i] for i in order]


def collect(records, vectors):
    base = _reduce(vectors, 50)
    points = project(base)
    # Sin el título: si no, las palabras de un solo artículo dan nombre al grupo.
    topic, names = topics(base, [_plain(r["text"]).lower() for r in records],
                          [r["arxiv_id"] for r in records])
    types = sorted({r["type"] for r in records})
    articles, index = [], {}
    for r in records:
        if r["arxiv_id"] not in index:
            index[r["arxiv_id"]] = len(articles)
            articles.append({"id": r["arxiv_id"], "title": r["title"] or r["arxiv_id"],
                             "source": _source(r["arxiv_id"])})
    return {
        "x": [round(float(v), 2) for v in points[:, 0]],
        "y": [round(float(v), 2) for v in points[:, 1]],
        "z": [round(float(v), 2) for v in points[:, 2]],
        "topic": topic, "topics": names,
        "source": [_source(r["arxiv_id"]) for r in records], "sources": SOURCES,
        "type": [types.index(r["type"]) for r in records], "types": types,
        "article": [index[r["arxiv_id"]] for r in records], "articles": articles,
        "section": [str(r.get("section_title") or "")[:70] for r in records],
        "snippet": [_plain(r["text"])[:SNIPPET] for r in records],
        "date": datetime.now().strftime("%d/%m/%Y %H:%M"),
    }


PAGE = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Mapa del índice</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{font:14px/1.45 "Segoe UI",system-ui,sans-serif;color:#e8ecf8;overflow:hidden;
 background:radial-gradient(1200px 800px at 65% 40%,#182044 0%,#0b0f1f 55%,#06070e 100%)}
#plot{position:fixed;inset:0}
.panel{position:fixed;background:rgba(14,18,36,.72);border:1px solid rgba(140,160,255,.16);
 border-radius:16px;backdrop-filter:blur(14px);box-shadow:0 18px 50px rgba(0,0,0,.45)}
#side{top:16px;left:16px;bottom:16px;width:300px;padding:20px;display:flex;
 flex-direction:column;gap:14px}
h1{font-size:19px;font-weight:600;letter-spacing:.2px}
.sub{color:#8f9ac2;font-size:12px}
.stats{display:flex;gap:10px}
.stats div{flex:1;background:rgba(255,255,255,.045);border-radius:10px;padding:8px 10px}
.stats b{display:block;font-size:18px;font-variant-numeric:tabular-nums}
.stats span{color:#8f9ac2;font-size:11px}
.tabs{display:flex;background:rgba(255,255,255,.05);border-radius:10px;padding:3px}
.tabs button{flex:1;border:0;background:none;color:#9aa6cf;padding:7px;border-radius:8px;
 cursor:pointer;font:inherit}
.tabs button.on{background:linear-gradient(135deg,#5b7cfa,#8b5cf6);color:#fff}
input{width:100%;background:rgba(255,255,255,.06);border:1px solid rgba(140,160,255,.18);
 border-radius:10px;padding:9px 12px;color:inherit;font:inherit;outline:none}
input:focus{border-color:#7c8cff}
#legend{overflow:auto;flex:1;margin:0 -6px;scrollbar-width:thin;
 scrollbar-color:rgba(140,160,255,.3) transparent}
.item{display:flex;align-items:center;gap:10px;padding:6px 8px;border-radius:8px;cursor:pointer}
.item:hover{background:rgba(255,255,255,.06)}
.item.off{opacity:.32}
.dot{width:11px;height:11px;border-radius:50%;flex:none;box-shadow:0 0 10px currentColor}
.item span:nth-child(2){flex:1}
.item small{color:#8f9ac2;font-variant-numeric:tabular-nums}
.row{display:flex;gap:8px}
.row button{flex:1;background:rgba(255,255,255,.06);border:1px solid rgba(140,160,255,.18);
 color:inherit;border-radius:10px;padding:8px;cursor:pointer;font:inherit}
.row button:hover{background:rgba(255,255,255,.11)}
#card{right:16px;bottom:16px;width:360px;padding:18px;display:none}
#card h2{font-size:15px;font-weight:600;margin:6px 0 4px;padding-right:20px}
#card p{margin-top:10px;color:#c3cbea;max-height:30vh;overflow:auto}
#tag{font-size:11px;color:#9fb0ff;text-transform:uppercase;letter-spacing:.8px}
#close{position:absolute;top:10px;right:14px;cursor:pointer;color:#8f9ac2;font-size:18px}
@media (max-width:720px){#side{width:auto;right:16px;bottom:auto;max-height:55vh}#card{left:16px;width:auto}}
</style></head><body>
<div id="plot"></div>
<aside id="side" class="panel">
 <div><h1>Mapa del índice</h1><div class="sub" id="date"></div></div>
 <div class="stats"><div><b id="nf"></b><span>fragmentos</span></div>
  <div><b id="na"></b><span>artículos</span></div></div>
 <div class="tabs"><button data-mode="topic" class="on">Temas</button>
  <button data-mode="source">Fuente</button><button data-mode="type">Tipo</button></div>
 <input id="search" placeholder="Buscar un artículo por título…">
 <div id="legend"></div>
 <div class="row"><button id="spin">⏸ Parar giro</button><button id="reset">⟲ Centrar</button></div>
 <div class="sub">Arrastra para girar, rueda para acercar, clic en un punto para leerlo.
  Doble clic en la leyenda deja solo ese grupo.</div>
</aside>
<div id="card" class="panel"><span id="close">×</span><div id="tag"></div><h2 id="title"></h2>
 <div class="sub" id="meta"></div><p id="text"></p></div>
<script>__PLOTLY__</script>
<script id="datos" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('datos').textContent);
const PALETTE = ['#6e8bff','#2dd4bf','#fbbf24','#fb7185','#38bdf8','#a78bfa','#fb923c',
                 '#4ade80','#f472b6','#e2e8f0'];
const TYPES = {article:'Resumen del artículo',paragraph:'Párrafo',equation:'Ecuación',
  list:'Lista',table:'Tabla',figure:'Figura',math_result:'Teorema o definición',
  proof:'Demostración',algorithm:'Algoritmo',code:'Código',abstract:'Resumen'};
const $ = id => document.getElementById(id);
const safe = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const names = {topic: D.topics, source: D.sources, type: D.types.map(t => TYPES[t] || t)};
let mode = 'topic', hidden = new Set(), query = '', spinning = true, angle = 0.8;
const camera = () => ({eye:{x:1.2*Math.cos(angle), y:1.2*Math.sin(angle), z:0.45}});

function matches(){
  if(!query) return null;
  const q = query.toLowerCase();
  return new Set(D.articles.map((a,i) => a.title.toLowerCase().includes(q) ? i : -1));
}
function traces(){
  const found = matches(), out = [], star = [];
  const groups = names[mode].map(() => []);
  D.x.forEach((_, i) => {
    const g = D[mode][i];
    if(hidden.has(g)) return;
    groups[g].push(i);
    if(found && found.has(D.article[i])) star.push(i);
  });
  const make = (ids, marker, name) => ({type:'scatter3d', mode:'markers', name,
    x:ids.map(i=>D.x[i]), y:ids.map(i=>D.y[i]), z:ids.map(i=>D.z[i]), customdata:ids, marker,
    text:ids.map(i => safe(D.articles[D.article[i]].title.slice(0,70)) + '<br><i>' +
      safe(names.type[D.type[i]]) + '</i>'),
    hovertemplate:'%{text}<extra></extra>'});
  groups.forEach((ids, g) => {
    if(ids.length) out.push(make(ids, {size:2.3, color:PALETTE[g % PALETTE.length],
      opacity: found ? 0.12 : 0.78, line:{width:0}}, names[mode][g]));
  });
  const heads = groups.flat().filter(i => D.types[D.type[i]] === 'article');
  if(heads.length && !found) out.push(make(heads, {size:3.4, symbol:'diamond', color:'#ffffff',
    opacity:0.55, line:{width:0}}, 'artículos'));
  if(star.length) out.push(make(star, {size:4.2, color:'#fff7ae', opacity:1}, 'búsqueda'));
  return out;
}
const axis = {visible:false, showspikes:false};
const layout = {paper_bgcolor:'rgba(0,0,0,0)', showlegend:false, margin:{l:0,r:0,t:0,b:0},
  uirevision:'fijo', hoverlabel:{bgcolor:'#121833', bordercolor:'#5b7cfa',
  font:{color:'#e8ecf8', family:'Segoe UI, sans-serif', size:12}},
  scene:{xaxis:axis, yaxis:axis, zaxis:axis, aspectmode:'data', camera:camera(),
         domain:{x:[0.12,1], y:[0,1]}}};
function draw(){ Plotly.react('plot', traces(), layout, {displayModeBar:false, responsive:true}); }
function legend(){
  const count = names[mode].map(() => 0);
  D[mode].forEach(g => count[g]++);
  $('legend').textContent = '';
  names[mode].forEach((name, g) => {
    const row = document.createElement('div');
    row.className = 'item' + (hidden.has(g) ? ' off' : '');
    const dot = document.createElement('i'); dot.className = 'dot';
    dot.style.background = dot.style.color = PALETTE[g % PALETTE.length];
    const label = document.createElement('span'); label.textContent = name;
    const total = document.createElement('small'); total.textContent = count[g].toLocaleString('es');
    row.append(dot, label, total);
    row.onclick = () => { hidden.has(g) ? hidden.delete(g) : hidden.add(g); legend(); draw(); };
    row.ondblclick = () => { hidden = new Set(names[mode].map((_,i)=>i).filter(i => i !== g));
                             legend(); draw(); };
    $('legend').append(row);
  });
}
function show(i){
  const a = D.articles[D.article[i]];
  $('tag').textContent = names.type[D.type[i]] + ' · ' + D.sources[D.source[i]];
  $('title').textContent = a.title;
  $('meta').textContent = (D.section[i] ? D.section[i] + ' · ' : '') + a.id;
  $('text').textContent = D.snippet[i] + '…';
  $('card').style.display = 'block';
}
function stop(){ spinning = false; $('spin').textContent = '▶ Girar'; }
function turn(){
  if(spinning){ angle += 0.0025; Plotly.relayout('plot', {'scene.camera.eye': camera().eye}); }
  setTimeout(() => requestAnimationFrame(turn), 40);
}
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach(o => o.classList.toggle('on', o === b));
  mode = b.dataset.mode; hidden = new Set(); legend(); draw();
});
$('search').oninput = e => { query = e.target.value.trim(); draw(); };
$('close').onclick = () => $('card').style.display = 'none';
$('spin').onclick = () => { spinning = !spinning;
  $('spin').textContent = spinning ? '⏸ Parar giro' : '▶ Girar'; };
$('reset').onclick = () => { angle = 0.8; Plotly.relayout('plot', {'scene.camera': camera()}); };
$('plot').addEventListener('mousedown', stop, true);
$('plot').addEventListener('wheel', stop, true);
$('nf').textContent = D.x.length.toLocaleString('es');
$('na').textContent = D.articles.length.toLocaleString('es');
$('date').textContent = 'Generado el ' + D.date;
legend(); draw();
$('plot').on('plotly_click', e => { stop(); show(e.points[0].customdata); });
turn();
</script></body></html>
"""


def build_map(index_dir=INDEX_DIR):
    """Escribe <índice>/mapa.html y devuelve su ruta."""
    from plotly.offline import get_plotlyjs

    index_dir = Path(index_dir)
    records = json.loads((index_dir / "records.json").read_text(encoding="utf-8"))
    vectors = np.load(index_dir / "vectors.npy")
    # "<" escapado: ningún texto de un artículo puede cerrar la etiqueta <script>.
    data = json.dumps(collect(records, vectors), ensure_ascii=False,
                      separators=(",", ":")).replace("<", "\\u003c")
    page = PAGE.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", data)
    path = index_dir / MAP_FILE
    part = path.with_suffix(".part")
    part.write_text(page, encoding="utf-8")
    part.replace(path)
    return path


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    print(f"Mapa: {build_map()} ({time.time() - start:.0f} s)")
