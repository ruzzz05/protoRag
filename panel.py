"""Una sola página con las citas, el filtro de calidad y el mapa del índice.

Escribe outputs/panel.html con tres pestañas:
  Citas      la página de citas.html (la genera citas.py)
  Calidad    JCR y ICORE de cada artículo publicado (lo genera calidad.py)
  Embeddings el mapa 3D del índice, index/mapa.html (lo genera mapa.py)
Las dos primeras van dentro del fichero; el mapa pesa varios MB y se enlaza por su ruta,
así que el panel tiene que quedarse en outputs/ junto a la carpeta protoRag.
Contiene principios de fragmentos de los artículos: no publicarlo.

Uso: python panel.py
"""
import csv
import html
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from config import DATA_DIR, INDEX_DIR

CALIDAD = r"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Calidad</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0f1320;color:#e6e9f2;font:14px/1.45 system-ui,Segoe UI,sans-serif;padding:24px}
h1{font-size:20px;margin:0 0 4px}.sub{color:#8d97b5;font-size:12px;margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:18px}
.card{background:#171c2a;border:1px solid #2a3150;border-radius:10px;padding:14px;cursor:pointer}
.card.on{border-color:#6f9bff}.card b{display:block;font-size:26px}.card span{color:#8d97b5;font-size:12px}
.panel{background:#171c2a;border:1px solid #2a3150;border-radius:10px;padding:16px;margin-bottom:18px}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#8d97b5;margin:0 0 10px}
.row{display:grid;grid-template-columns:280px 1fr 40px;gap:10px;align-items:center;margin:5px 0;cursor:pointer}
.row.on .lab{color:#fff;font-weight:600}.lab{color:#b7c0d8;font-size:13px}.bar{background:#10131c;border-radius:4px;height:14px}
.bar i{display:block;height:100%;border-radius:4px}.num{text-align:right}
.tools{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}input,select,button{background:#10131c;color:#e6e9f2;border:1px solid #2a3150;border-radius:6px;padding:7px 9px;font:inherit}
input{flex:1;min-width:200px}table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;color:#8d97b5;font-size:11px;text-transform:uppercase;padding:6px;border-bottom:1px solid #2a3150;position:sticky;top:0;background:#171c2a}
td{padding:6px;border-bottom:1px solid #20263d;vertical-align:top}.m{color:#8d97b5}
.tag{display:inline-block;padding:1px 8px;border-radius:9px;font-size:11px}.pasa{background:#1d4d36;color:#8be0b2}.revisar{background:#5a4a1a;color:#f2d27a}.no{background:#4d2020;color:#f09a9a}
a{color:#8fb1ff;text-decoration:none}.note{color:#7b86a3;font-size:12px;margin-top:8px}
</style></head><body>
<h1>Filtro de calidad de los artículos publicados</h1>
<div class="sub">Generado el __DATE__ · revistas por cuartil JCR, o Scimago si JCR no las tiene (pasan Q1 y Q2) · congresos por rango ICORE 2026 (pasan A* y A). Los preprints sin versión publicada no entran.</div>
<div class="cards" id="cards"></div>
<div class="panel"><h2>Motivo (clic para filtrar la tabla)</h2><div id="why"></div></div>
<div class="panel"><div class="tools"><input id="q" placeholder="Buscar por título o revista..."><select id="fd"><option value="">Todas las decisiones</option><option>pasa</option><option>revisar</option><option>no pasa</option></select><button id="reset">Quitar filtros</button><span class="m" id="count"></span></div>
<div style="max-height:560px;overflow:auto"><table><thead><tr><th>Decisión</th><th>Citas</th><th>Título</th><th>Publicado en</th><th>JCR</th><th>Scimago</th><th>ICORE</th><th>Motivo</th></tr></thead><tbody id="body"></tbody></table></div>
<div class="note">«Revisar» = no se puede decidir solo: congreso fuera de ICORE, colección de libros (no se sabe el congreso), revista sin JCR o sin cuartil todavía.</div></div>
<script>
const D = __DATA__;
const state = {d: "", w: "", q: ""};
const el = (tag, props = {}, kids = []) => { const n = Object.assign(document.createElement(tag), props); kids.forEach(k => n.append(k)); return n; };
const cls = d => d === "pasa" ? "pasa" : d === "no pasa" ? "no" : "revisar";
const view = () => D.filter(r => (!state.d || r.decision === state.d) && (!state.w || r.motivo === state.w) &&
  (!state.q || (r.titulo + " " + r.publicado_en).toLowerCase().includes(state.q)));
function cards() {
  const box = document.getElementById("cards"); box.replaceChildren();
  [["", D.length, "artículos publicados"], ["pasa", D.filter(r => r.decision === "pasa").length, "pasan el filtro"],
   ["revisar", D.filter(r => r.decision === "revisar").length, "a revisar"], ["no pasa", D.filter(r => r.decision === "no pasa").length, "no pasan"]]
    .forEach(([d, n, t]) => { const c = el("div", {className: "card" + (state.d === d ? " on" : "")}, [el("b", {textContent: n}), el("span", {textContent: t})]);
      c.onclick = () => { state.d = d; state.w = ""; draw(); }; box.append(c); });
}
function why() {
  const box = document.getElementById("why"); box.replaceChildren();
  const counts = {}; D.forEach(r => { counts[r.motivo] = counts[r.motivo] || {n: 0, d: r.decision}; counts[r.motivo].n++; });
  const max = Math.max(...Object.values(counts).map(v => v.n));
  const col = {pasa: "#4fc38a", revisar: "#e6b84f", "no pasa": "#e06a6a"};
  Object.entries(counts).sort((a, b) => ({pasa: 0, revisar: 1, "no pasa": 2}[a[1].d] - {pasa: 0, revisar: 1, "no pasa": 2}[b[1].d]) || b[1].n - a[1].n)
    .forEach(([m, v]) => { const i = el("i"); i.style.width = (100 * v.n / max) + "%"; i.style.background = col[v.d];
      const row = el("div", {className: "row" + (state.w === m ? " on" : "")}, [el("span", {className: "lab", textContent: m}), el("div", {className: "bar"}, [i]), el("span", {className: "num", textContent: v.n})]);
      row.onclick = () => { state.w = state.w === m ? "" : m; state.d = ""; draw(); }; box.append(row); });
}
function table() {
  const rows = view(), body = document.getElementById("body"); body.replaceChildren();
  rows.forEach(r => {
    const t = el("td", {}, [r.doi ? el("a", {href: "https://doi.org/" + r.doi, target: "_blank", rel: "noopener", textContent: r.titulo}) : document.createTextNode(r.titulo)]);
    body.append(el("tr", {}, [el("td", {}, [el("span", {className: "tag " + cls(r.decision), textContent: r.decision})]), el("td", {textContent: r.citas}), t,
      el("td", {className: "m", textContent: r.publicado_en}), el("td", {textContent: r.jcr}), el("td", {textContent: r.scimago}), el("td", {textContent: r.icore}), el("td", {className: "m", textContent: r.motivo})]));
  });
  document.getElementById("count").textContent = rows.length + " de " + D.length;
}
function draw() { document.getElementById("fd").value = state.d; cards(); why(); table(); }
document.getElementById("q").oninput = e => { state.q = e.target.value.toLowerCase(); table(); };
document.getElementById("fd").onchange = e => { state.d = e.target.value; state.w = ""; draw(); };
document.getElementById("reset").onclick = () => { state.d = state.w = state.q = ""; document.getElementById("q").value = ""; draw(); };
draw();
</script></body></html>"""

SHELL = r"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Panel del proyecto</title>
<style>*{box-sizing:border-box}html,body{height:100%;margin:0;background:#0f1320;color:#e6e9f2;font:14px system-ui,Segoe UI,sans-serif}
body{display:flex;flex-direction:column}nav{display:flex;gap:6px;padding:10px 16px;border-bottom:1px solid #2a3150;align-items:center}
nav b{margin-right:16px}nav button{background:none;border:1px solid transparent;color:#b7c0d8;border-radius:8px;padding:7px 14px;font:inherit;cursor:pointer}
nav button.on{background:#171c2a;border-color:#6f9bff;color:#fff}nav span{margin-left:auto;color:#7b86a3;font-size:12px}
iframe{flex:1;border:0;width:100%;display:none;background:#0f1320}iframe.on{display:block}</style></head><body>
<nav><b>Panel</b><button data-t="citas" class="on">Citas</button><button data-t="calidad">Calidad (JCR e ICORE)</button><button data-t="mapa">Embeddings</button><span>Generado el __DATE__ · no publicar</span></nav>
<iframe id="citas" class="on" srcdoc="__CITAS__"></iframe><iframe id="calidad" srcdoc="__CALIDAD__"></iframe><iframe id="mapa" data-src="__MAPA__"></iframe>
<script>document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
document.querySelectorAll("nav button,iframe").forEach(x => x.classList.remove("on")); b.classList.add("on");
const f = document.getElementById(b.dataset.t); f.classList.add("on"); if (f.dataset.src && !f.src) f.src = f.dataset.src;});</script></body></html>"""


def build_calidad(rows):
    data = [{k: r[k] for k in ("decision", "motivo", "jcr", "scimago", "icore", "citas", "titulo", "publicado_en", "doi")}
            for r in rows]
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return CALIDAD.replace("__DATA__", blob).replace("__DATE__", datetime.now().strftime("%d/%m/%Y"))


def build_panel(citas_page, rows, map_path):
    return (SHELL.replace("__DATE__", datetime.now().strftime("%d/%m/%Y"))
            .replace("__CITAS__", html.escape(citas_page, quote=True))
            .replace("__CALIDAD__", html.escape(build_calidad(rows), quote=True))
            .replace("__MAPA__", html.escape(map_path, quote=True)))


def write_panel(data_dir=DATA_DIR, index_dir=INDEX_DIR):
    data_dir = Path(data_dir)
    citas_page = (data_dir / "citas.html").read_text(encoding="utf-8")
    with open(data_dir / "calidad.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    relative = Path(os.path.relpath(Path(index_dir) / "mapa.html", data_dir)).as_posix()
    target = data_dir / "panel.html"
    target.write_text(build_panel(citas_page, rows, relative), encoding="utf-8")
    return target


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Panel: {write_panel()}")
