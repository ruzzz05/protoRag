"""Página web autocontenida con las citas: gráficos y tabla ordenable (outputs/citas.html).

    python citas_html.py        # a partir de outputs/citas.csv

Se genera sola al ejecutar citas.py. Funciona sin conexión.
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from config import DATA_DIR

PAGE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Citas de los artículos</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{background:#0d1017;color:#d9deea;font:14px/1.45 system-ui,"Segoe UI",sans-serif;padding:28px 32px 60px}
h1{font-size:22px;color:#fff}
h2{font-size:13px;font-weight:600;color:#9aa5c0;text-transform:uppercase;letter-spacing:.06em;margin-bottom:12px}
.sub{color:#7b86a3;margin:4px 0 22px;font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:18px}
.card,.panel{background:#151a26;border:1px solid #232a3b;border-radius:12px}
.card{padding:14px 16px}
.card b{display:block;font-size:26px;color:#fff;font-weight:650}
.card span{font-size:12px;color:#7b86a3}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;margin-bottom:14px}
.panel{padding:16px 18px}
.row{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:13px;cursor:pointer;border-radius:6px;padding:2px 4px}
.row:hover,.row.on{background:#1d2436}
.row .lab{width:88px;flex:none;color:#b7c0d8}
.row .bar{flex:1;height:16px;background:#1b2132;border-radius:4px;overflow:hidden;display:flex}
.row .bar i{display:block;height:100%}
.row .num{width:34px;text-align:right;color:#fff;font-variant-numeric:tabular-nums}
.top .row{cursor:default}
.top .lab{width:auto;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.top .bar{flex:none;width:42%}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;font-size:12px;color:#9aa5c0}
.legend s{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px;text-decoration:none}
.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
input,select,button{background:#0f1420;color:#d9deea;border:1px solid #2a3248;border-radius:8px;padding:7px 10px;font:inherit}
input{flex:1;min-width:200px}
button{cursor:pointer}
button:hover{background:#1d2436}
.tablewrap{overflow:auto;max-height:70vh;border-radius:8px}
table{width:100%;border-collapse:collapse}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #1f2638;vertical-align:top}
th{position:sticky;top:0;background:#151a26;color:#9aa5c0;font-size:12px;text-transform:uppercase;letter-spacing:.05em;cursor:pointer;white-space:nowrap}
th:hover{color:#fff}
td.n{text-align:right;font-variant-numeric:tabular-nums;font-weight:650;color:#fff;white-space:nowrap}
td.m{color:#8a95b0;font-size:12px}
a{color:#8fb4ff;text-decoration:none}a:hover{text-decoration:underline}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;color:#0d1017;font-weight:600}
.count{color:#7b86a3;font-size:12px;margin-left:auto}
.note{color:#7b86a3;font-size:12px;margin-top:10px}
.pre{background:repeating-linear-gradient(45deg,#3a4262,#3a4262 3px,#1b2132 3px,#1b2132 6px)}
.sw{display:inline-flex;gap:8px;align-items:center;color:#b7c0d8;font-size:13px;cursor:pointer;margin-bottom:16px}
.sw input{flex:none;min-width:0;accent-color:#6f9bff}
</style></head><body>
<h1>Citas de los artículos relevantes</h1>
<p class="sub" id="sub"></p>
<label class="sw"><input type="checkbox" id="withpre"><span>Contar también los preprints (<b id="npre"></b>, rayados en el gráfico)</span></label>
<div class="cards" id="cards"></div>
<div class="grid">
  <div class="panel"><h2>Cuántos artículos según sus citas</h2><div id="dist"></div>
    <p class="note">Clic en una barra para filtrar la tabla. Rayado = preprints, sin versión publicada.</p></div>
  <div class="panel"><h2>Por fuente</h2><div id="src"></div><div class="legend" id="legend"></div></div>
</div>
<div class="panel top" style="margin-bottom:14px"><h2>Los 10 más citados</h2><div id="top"></div></div>
<div class="panel">
  <h2>Todos los artículos</h2>
  <div class="tools">
    <input id="q" placeholder="Buscar por título o revista...">
    <select id="fs"><option value="">Todas las fuentes</option></select>
    <select id="fb"><option value="">Todas las citas</option></select>
    <button id="reset">Quitar filtros</button>
    <span class="count" id="count"></span>
  </div>
  <div class="tablewrap"><table><thead><tr id="head"></tr></thead><tbody id="body"></tbody></table></div>
  <p class="note">«Semantic Scholar» = cifra tomada de allí porque OpenAlex no tenía el artículo. Las citas cambian con el tiempo.</p>
</div>
<script>
const D = __DATA__;
const BUCKETS = [["0 citas",0,0],["1-4",1,4],["5-19",5,19],["20-49",20,49],["50 o más",50,1e9]];
const BCOL = ["#4a5170","#5a79d6","#6f9bff","#8fd0ff","#ffd479"];
const SCOL = {"arXiv":"#7aa2ff","Science Direct":"#4fd1a5","IEEE":"#ffc857","Springer":"#ff7a90"};
const bucket = c => BUCKETS.findIndex(b => c >= b[1] && c <= b[2]);
const el = (tag, props = {}, kids = []) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k === "text" ? e.textContent = v : e[k] = v;
  kids.forEach(k => e.append(k)); return e;
};
const state = {q: "", s: "", b: "", key: "c", dir: -1, pre: false};
const view = () => state.pre ? D : D.filter(r => !r.p);
const sources = [...new Set(D.map(r => r.s))];
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m-1] + s[m]) / 2; };

document.getElementById("sub").textContent = "Generado el __DATE__ · fuente: OpenAlex y Semantic Scholar";
function drawCards() {
  const V = view(), box = document.getElementById("cards"); box.replaceChildren();
  [[V.length, state.pre ? "artículos (con preprints)" : "artículos publicados"], [V.reduce((a, r) => a + r.c, 0), "citas en total"],
   [median(V.map(r => r.c)), "mediana por artículo"], [V.filter(r => r.c >= 20).length, "con 20 o más citas"],
   [V.filter(r => r.c === 0).length, "sin ninguna cita"]]
    .forEach(([n, t]) => box.append(el("div", {className: "card"}, [el("b", {text: n}), el("span", {text: t})])));
}

function bar(parts) {
  const total = parts.reduce((a, p) => a + p[0], 0) || 1;
  return el("div", {className: "bar"}, parts.filter(p => p[0]).map(p => {
    const i = el("i", {title: p[2] || ""}); i.style.width = (100 * p[0] / total) + "%"; i.style.background = p[1]; return i; }));
}
function drawDist() {
  const box = document.getElementById("dist"); box.replaceChildren();
  const own = BUCKETS.map((b, i) => D.filter(r => bucket(r.c) === i && !r.p).length);
  const pre = BUCKETS.map((b, i) => D.filter(r => bucket(r.c) === i && r.p).length);
  const max = Math.max(...own.map((n, i) => n + pre[i]));
  own.forEach((n, i) => {
    const bars = el("div", {className: "bar"});
    const a = el("i", {title: "Publicados: " + n}); a.style.width = (100 * n / max) + "%"; a.style.background = BCOL[i];
    const p = el("i", {className: "pre", title: "Preprints: " + pre[i]}); p.style.width = (100 * pre[i] / max) + "%"; p.style.opacity = state.pre ? 1 : .55;
    bars.append(a, p);
    const row = el("div", {className: "row" + (state.b === String(i) ? " on" : "")}, [el("span", {className: "lab", text: BUCKETS[i][0]}), bars,
      el("span", {className: "num", text: n + (state.pre ? pre[i] : 0), title: pre[i] + " preprints"})]);
    row.onclick = () => { state.b = state.b === String(i) ? "" : String(i); sync(); };
    box.append(row);
  });
}
function drawSources() {
  const box = document.getElementById("src"); box.replaceChildren();
  sources.forEach(s => {
    const mine = view().filter(r => r.s === s);
    if (!mine.length) return;
    const parts = BUCKETS.map((b, i) => [mine.filter(r => bucket(r.c) === i).length, BCOL[i], b[0] + ": " + mine.filter(r => bucket(r.c) === i).length]);
    const row = el("div", {className: "row" + (state.s === s ? " on" : "")}, [el("span", {className: "lab", text: s}), bar(parts), el("span", {className: "num", text: mine.length})]);
    row.title = "Mediana: " + median(mine.map(r => r.c)) + " citas";
    row.onclick = () => { state.s = state.s === s ? "" : s; sync(); };
    box.append(row);
  });
  const lg = document.getElementById("legend"); lg.replaceChildren();
  BUCKETS.forEach((b, i) => { const sw = el("s"); sw.style.background = BCOL[i]; lg.append(el("span", {}, [sw, b[0]])); });
}
function drawTop() {
  const box = document.getElementById("top"); box.replaceChildren();
  const top = [...view()].sort((a, b) => b.c - a.c).slice(0, 10), max = top[0].c || 1;
  top.forEach(r => {
    const f = el("i"); f.style.width = (100 * r.c / max) + "%"; f.style.background = SCOL[r.s] || "#6f9bff";
    const bars = el("div", {className: "bar"}, [f]);
    box.append(el("div", {className: "row", title: r.t}, [el("span", {className: "lab", text: r.t}), bars, el("span", {className: "num", text: r.c})]));
  });
}
const link = r => {
  const url = r.d ? "https://doi.org/" + r.d : /^\d{4}\.\d{4,5}/.test(r.id) ? "https://arxiv.org/abs/" + r.id.replace(/v\d+$/, "") : "";
  return url ? el("a", {href: url, target: "_blank", rel: "noopener", text: r.t}) : el("span", {text: r.t});
};
const COLS = [["c", "Citas"], ["y", "Año"], ["s", "Fuente"], ["t", "Título"], ["v", "Publicado en"], ["p", "Estado"], ["k", "Cifra de"]];
function drawTable() {
  const head = document.getElementById("head"); head.replaceChildren();
  COLS.forEach(([k, name]) => {
    const th = el("th", {text: name + (state.key === k ? (state.dir > 0 ? " ▲" : " ▼") : "")});
    th.onclick = () => { state.dir = state.key === k ? -state.dir : (k === "c" || k === "y" ? -1 : 1); state.key = k; drawTable(); };
    head.append(th);
  });
  const q = state.q.toLowerCase();
  const rows = view().filter(r => (!state.s || r.s === state.s) && (state.b === "" || bucket(r.c) === +state.b)
    && (!q || (r.t + " " + r.v).toLowerCase().includes(q)))
    .sort((a, b) => { const x = a[state.key] ?? "", y = b[state.key] ?? "";
      return (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y), "es")) * state.dir; });
  document.getElementById("count").textContent = rows.length + " de " + view().length;
  const body = document.getElementById("body"); body.replaceChildren();
  rows.forEach(r => {
    const pill = el("span", {className: "pill", text: r.s}); pill.style.background = SCOL[r.s] || "#6f9bff";
    body.append(el("tr", {}, [el("td", {className: "n", text: r.c}), el("td", {className: "m", text: r.y ?? ""}),
      el("td", {}, [pill]), el("td", {}, [link(r)]), el("td", {className: "m", text: r.v}), el("td", {className: "m", text: r.p ? "preprint" : "publicado"}),
      el("td", {className: "m", text: r.k})]));
  });
}
function sync() {
  document.getElementById("fs").value = state.s; document.getElementById("fb").value = state.b;
  drawCards(); drawDist(); drawSources(); drawTop(); drawTable();
}
document.getElementById("npre").textContent = D.filter(r => r.p).length;
document.getElementById("withpre").onchange = e => { state.pre = e.target.checked; sync(); };
sources.forEach(s => document.getElementById("fs").append(el("option", {value: s, text: s})));
BUCKETS.forEach((b, i) => document.getElementById("fb").append(el("option", {value: i, text: b[0]})));
document.getElementById("q").oninput = e => { state.q = e.target.value; drawTable(); };
document.getElementById("fs").onchange = e => { state.s = e.target.value; sync(); };
document.getElementById("fb").onchange = e => { state.b = e.target.value; sync(); };
document.getElementById("reset").onclick = () => { Object.assign(state, {q: "", s: "", b: ""}); document.getElementById("q").value = ""; sync(); };
sync();
</script></body></html>
"""


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_preprint(row) -> bool:
    """Sin revista ni congreso: OpenAlex solo lo sitúa en arXiv (o en ningún sitio)."""
    return (row["publicado_en"] or "").strip().lower() in ("", "arxiv", "arxiv.org")


def build_html(rows) -> str:
    """Página a partir de las filas de citas.csv. Sin cifra, el artículo no se muestra."""
    data = [{
        "c": int(r["citas"]), "y": _int(r["año"]), "s": r["fuente"], "t": r["titulo"], "d": r["doi"],
        "v": r["publicado_en"], "id": r["id"], "p": is_preprint(r),
        "k": "Semantic Scholar" if r["openalex"] == "Semantic Scholar" else "OpenAlex",
    } for r in rows if str(r["citas"]).strip() != ""]
    # "<" escapado: un título con "</script>" no puede cerrar la etiqueta.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return (PAGE.replace("__DATA__", payload)
            .replace("__DATE__", datetime.now().strftime("%d/%m/%Y")))


def write_html(csv_path, html_path=None) -> Path:
    csv_path = Path(csv_path)
    html_path = Path(html_path) if html_path else csv_path.with_suffix(".html")
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    html_path.write_text(build_html(rows), encoding="utf-8")
    return html_path


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    source = Path(DATA_DIR) / "citas.csv"
    if not source.is_file():
        raise SystemExit(f"No existe {source}. Ejecuta antes python citas.py")
    print(f"Página: {write_html(source)}")
