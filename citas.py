"""Número de citas de los artículos relevantes, según OpenAlex (https://openalex.org).

    python citas.py

Escribe <datos>/citas.csv, ordenado de más a menos citado. Cada artículo se busca por DOI
(en arXiv, el DOI 10.48550/arXiv.<id>) y, además, por título: si hay una versión publicada
del mismo trabajo con más citas, se usa esa cifra. "citas" vacío = no está en OpenAlex.

Si ya hay un citas.csv, los títulos comprobados no se vuelven a buscar: cada ejecución avanza
por donde se quedó la anterior. Para recalcular todo, borrar el fichero.

No envía datos personales: solo DOI y títulos. OPENALEX_API_KEY, si está, se usa.
"""
import csv
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from pathlib import Path

import citas_html
import pdfs
import registro
import resultados
from config import DATA_DIR

API = "https://api.openalex.org/works"
BATCH = 100          # DOI por petición: cada petición gasta cuota diaria
RETRIES = 4          # sin clave, OpenAlex pide a veces esperar unos segundos
RETRY_WAIT = 15
FIELDS = "id,doi,title,cited_by_count,publication_year,primary_location,authorships"
COLUMNS = ["citas", "año", "fuente", "titulo", "doi", "publicado_en", "titulo_comprobado", "openalex", "id"]


class CitasError(RuntimeError):
    pass


def _words(text):
    plain = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", plain.lower().replace("&", " and "))


def _key(title):
    return "".join(_words(title))


def _surnames(authors):
    names = set()
    for author in authors or []:
        words = _words(author.split(",")[0]) if "," in author else _words(author)[-1:]
        names.update(w for w in words if len(w) > 1)
    return names


def _query(filtering, per_page):
    params = {"filter": filtering, "per-page": per_page, "select": FIELDS}
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(RETRIES + 1):
        status, _, body, _ = pdfs.http_get(url)
        if status != 429 or attempt == RETRIES:
            break
        time.sleep(RETRY_WAIT)
    if status != 200:
        raise CitasError(f"OpenAlex respondió HTTP {status}")
    return json.loads(body).get("results") or []


def _doi_of(record):
    if record["doi"]:
        return record["doi"].lower()
    arxiv = re.match(r"^(\d{4}\.\d{4,5})(v\d+)?$", record["id"])
    return f"10.48550/arxiv.{arxiv[1]}" if arxiv else None


def _same_work(record, work):
    if _key(work.get("title")) != _key(record["title"]):
        return False
    mine = _surnames(record["authors"])
    theirs = {w for a in work.get("authorships") or []
              for w in _words((a.get("author") or {}).get("display_name"))}
    return not mine or bool(mine & theirs)


def _as_work(row):
    """La cifra de una ejecución anterior, con la forma de una ficha de OpenAlex."""
    return {"id": row["openalex"], "cited_by_count": int(row["citas"]),
            "primary_location": {"source": {"display_name": row["publicado_en"]}}}


def count(records, show=lambda *_: None, previous=None):
    """Filas ordenadas de más a menos citado. `previous`: filas anteriores por id."""
    dois = {}
    for record in records:
        doi = _doi_of(record)
        if doi and "," not in doi and "|" not in doi:
            dois[doi] = None
    wanted = list(dois)
    for start in range(0, len(wanted), BATCH):
        for work in _query("doi:" + "|".join(wanted[start:start + BATCH]), 200):
            doi = (work.get("doi") or "").lower().removeprefix("https://doi.org/")
            dois[doi] = work

    rows = []
    searching = True          # hasta que OpenAlex diga que no queda cuota
    for number, record in enumerate(records, start=1):
        show(f"{number}/{len(records)}")
        found = [dois[_doi_of(record)]] if dois.get(_doi_of(record)) else []
        # Por título: arXiv suele tener otra ficha para la versión publicada.
        checked = "no hace falta"
        before = (previous or {}).get(record["id"]) or {}
        if before.get("citas"):
            found.append(_as_work(before))
        if before.get("titulo_comprobado") == "si":
            checked = "si"
        elif record["source"] == "arxiv" or not found:
            checked = "no"
            title = " ".join(_words(record["title"]))
            if title and searching:
                try:
                    found += [w for w in _query("title.search:" + title, 10)
                              if _same_work(record, w)]
                    checked = "si"
                except CitasError as e:
                    searching = False
                    show(f"{e}: se sigue solo con lo encontrado por DOI")
        best = max(found, key=lambda w: w.get("cited_by_count") or 0, default=None)
        place = ((best or {}).get("primary_location") or {}).get("source") or {}
        rows.append({
            "citas": (best.get("cited_by_count") or 0) if best else "",
            "año": record["year"] or "",
            "fuente": resultados.source_label(record["source"]),
            "titulo": record["title"],
            "doi": record["doi"] or "",
            "publicado_en": place.get("display_name") or record.get("venue") or "",
            "titulo_comprobado": checked,
            "openalex": (best or {}).get("id") or "",
            "id": record["id"],
        })
    return sorted(rows, key=lambda r: (r["citas"] == "", -(r["citas"] or 0), r["titulo"]))


def relevant_articles(data_dir):
    """Relevantes de todas las búsquedas, sin repetidos."""
    found = []
    for path in sorted(Path(data_dir).glob("busquedas/*/resultados.json")):
        for record in resultados.load_run(str(path.parent))[1]:
            if record["relevant"] is True:
                keys = set(registro.aliases(record["doi"], record["title"]))
                if not any(keys & other for other, _ in found):
                    found.append((keys, record))
    return [record for _, record in found]


def run(data_dir=DATA_DIR, show=lambda *_: None):
    records = relevant_articles(data_dir)
    path = Path(data_dir) / "citas.csv"
    previous = {}
    if path.is_file():
        with open(path, newline="", encoding="utf-8-sig") as f:
            previous = {row["id"]: row for row in csv.DictReader(f, delimiter=";")}
    rows = count(records, show=show, previous=previous)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    citas_html.write_html(path)
    return path


def main():
    from protoV3 import load_env

    load_env()
    try:
        path = run(show=lambda text: print(f"\r{text}", end="", flush=True))
    except CitasError as e:
        raise SystemExit(f"\n{e}. No se ha escrito nada.")
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    known = [int(r["citas"]) for r in rows if r["citas"] != ""]
    print(f"\nArtículos: {len(rows)} | en OpenAlex: {len(known)}")
    unchecked = sum(r["titulo_comprobado"] == "no" for r in rows)
    if unchecked:
        print(f"  Sin buscar por título (falta cuota): {unchecked}. Pueden tener más citas "
              "de las que figuran; repite más tarde (sigue donde se quedó) o con OPENALEX_API_KEY.")
    for label, low, high in (("sin citas", 0, 0), ("1-4", 1, 4), ("5-19", 5, 19),
                             ("20 o más", 20, 10 ** 9)):
        print(f"  {label:>9}: {sum(low <= c <= high for c in known)}")
    print("Más citados:")
    for row in rows[:10]:
        print(f"  {row['citas']:>4}  {row['año']}  {row['titulo'][:80]}")
    print(f"Tabla completa: {path}")
    print(f"Página con gráficos: {path.with_suffix('.html')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
