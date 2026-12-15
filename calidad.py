"""Filtro de calidad de los artículos publicados: JCR (revistas) e ICORE/CORE (congresos).

Para cada artículo de outputs/citas.csv con revista o congreso, mira en OpenAlex de qué
tipo es el origen (revista, congreso o colección de libros) y le pone:
  - revistas: el cuartil JIF de JCR (Q1 a Q4), cruzando por ISSN;
  - congresos: el rango ICORE (A*, A, B, C), cruzando por las siglas;
  - revistas que JCR no tiene: el cuartil SJR de Scimago (en su lista las actas de
    congreso no traen cuartil, así que a los congresos solo les sirve para saber si figuran).
Pasan las revistas Q1 y Q2 y los congresos A* y A. Lo que no se puede decidir
(revista sin cuartil, congreso fuera de ICORE, colección donde no se sabe qué congreso es)
queda como «revisar». Los preprints sin versión publicada no entran aquí.

Datos de entrada, en la carpeta de datos y sin subir a GitHub (JCR es de pago):
  jcr_revistas.csv  columnas issn;eissn;cuartil;... Salen del filtro por ISSN de
                    https://jcr.clarivate.com/jcr/browse-journals
  icore2026.csv     export oficial de https://portal.core.edu.au/conf-ranks/ (ICORE2026)
  scimagojr 2025.csv  «Download data» de https://www.scimagojr.com/journalrank.php (opcional)
Salida: calidad.csv.

Uso: python calidad.py
"""
import csv
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path

import citas_html
import pdfs
from config import DATA_DIR

API = "https://api.openalex.org/works"
COLUMNS = ["decision", "motivo", "tipo", "jcr", "scimago", "icore", "citas", "titulo", "publicado_en",
           "issn", "icore_nombre", "doi", "id"]
JOURNAL_PASS, CONFERENCE_PASS = {"Q1", "Q2"}, {"A*", "A"}

# Nombre del congreso (como lo escribe OpenAlex) -> siglas en ICORE.
CONFERENCES = [
    (r"association for computational linguistics|\bacl\b", "ACL"),
    (r"north american chapter", "NAACL"), (r"european chapter", "EACL"),
    (r"neural information processing systems", "NEURIPS"),
    (r"international conference on machine learning", "ICML"),
    (r"learning representations", "ICLR"), (r"empirical methods", "EMNLP"),
    (r"sigir", "SIGIR"), (r"acoustics,? speech", "ICASSP"),
    (r"robotics and automation", "ICRA"), (r"knowledge discovery and data mining", "KDD"),
    (r"international conference on computer vision|\(iccv\)", "ICCV"),
    (r"computer vision and pattern recognition", "CVPR"),
    (r"computer and communications security", "CCS"),
    (r"distributed computing systems", "ICDCS"), (r"web services", "ICWS"),
    (r"tools with artificial intelligence", "ICTAI"),
    (r"joint conference on neural networks", "IJCNN"),
    (r"asia-pacific software engineering", "APSEC"), (r"cooperative work in design", "CSCWD"),
    (r"aaai conference", "AAAI"), (r"european conference on computer systems", "EUROSYS"),
]


def name_key(name):
    """Nombre de revista sin mayúsculas ni signos, para cruzar cuando falla el ISSN."""
    return "name:" + re.sub(r"[^a-z0-9]+", "", name.lower().replace("&", "and"))


def load_jcr(path):
    """{ISSN, eISSN o nombre: fila} de jcr_revistas.csv."""
    found = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            for key in (row["issn"], row["eissn"]):
                if key and key != "N/A":
                    found[key] = row
            found[name_key(row["revista_jcr"])] = row
    return found


def load_icore(path):
    """{SIGLAS: (rango, nombre)} del export de CORE (sin cabecera)."""
    found = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) > 4:
                found.setdefault(row[2].strip().upper(), (row[4].strip(), row[1].strip()))
    return found


def load_scimago(path):
    """{ISSN sin guion o nombre: (título, tipo, cuartil SJR)} del CSV de Scimago."""
    found = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            value = (row["Title"], row["Type"], row["SJR Best Quartile"])
            for issn in re.findall(r"[0-9]{7}[0-9X]", row["Issn"]):
                found[issn] = value
            found.setdefault(name_key(row["Title"]), value)
    return found


def _scimago(table, issn, venue):
    digits = (issn or "").replace("-", "")
    return table.get(digits) or table.get(name_key(venue))


def is_preprint(row):
    return citas_html.is_preprint(row)


def acronym(venue):
    for pattern, acr in CONFERENCES:
        if re.search(pattern, venue, re.I):
            return acr
    return None


def _by_scimago(out, quartile, what):
    out["scimago"] = quartile
    return ("pasa" if quartile in JOURNAL_PASS else "no pasa"), f"{what}; Scimago {quartile}"


def _without_jcr(out, match, found):
    """Revista sin cuartil en JCR: se mira Scimago."""
    base = "revista nueva en JCR, sin cuartil aún" if match else "revista que no figura en JCR"
    if found and found[2] in ("Q1", "Q2", "Q3", "Q4"):
        return _by_scimago(out, found[2], base)
    return "revisar", base + ("; en Scimago sin cuartil" if found else "")


def classify(row, kind, issn, jcr, icore, scimago=None):
    """Fila de citas.csv + tipo de origen en OpenAlex -> fila de calidad.csv."""
    venue = row["publicado_en"]
    scimago = scimago or {}
    out = {"tipo": kind, "jcr": "", "scimago": "", "icore": "", "icore_nombre": "", "issn": issn or "",
           "citas": row["citas"], "titulo": row["titulo"], "publicado_en": venue,
           "doi": row["doi"], "id": row["id"]}
    acr = acronym(venue)
    if kind == "journal" or (kind == "sin dato" and not acr):
        match = jcr.get(issn or "") or jcr.get(name_key(venue))
        out["jcr"] = (match or {}).get("cuartil", "")
        if out["jcr"] in JOURNAL_PASS:
            decision, why = "pasa", f"revista JCR {out['jcr']}"
        elif out["jcr"] in ("Q3", "Q4"):
            decision, why = "no pasa", f"revista JCR {out['jcr']}"
        else:
            decision, why = _without_jcr(out, match, _scimago(scimago, issn, venue))
    elif kind == "book series":
        decision, why = "revisar", "colección de libros: no se sabe qué congreso es"
    else:
        rank, name = icore.get(acr or "", ("", ""))
        out["icore"], out["icore_nombre"] = rank, name
        if rank in CONFERENCE_PASS:
            decision, why = "pasa", f"congreso ICORE {rank}"
        elif rank in ("B", "C"):
            decision, why = "no pasa", f"congreso ICORE {rank}"
        elif rank:
            decision, why = "revisar", f"congreso ICORE «{rank}»: sin letra"
        else:
            found = _scimago(scimago, issn, venue)
            if found and found[2] in ("Q1", "Q2", "Q3", "Q4"):
                decision, why = _by_scimago(out, found[2], "congreso fuera de ICORE")
            elif found:
                decision, why = "revisar", "congreso fuera de ICORE; en Scimago pero sin cuartil"
            else:
                decision, why = "revisar", "congreso que no está en ICORE"
    out["decision"], out["motivo"] = decision, why
    return out


def fetch_sources(rows, key=None):
    """{id OpenAlex: (tipo, ISSN-L)} del origen no repositorio de cada artículo."""
    ids = [r["openalex"].rsplit("/", 1)[1] for r in rows if r["openalex"].startswith("http")]
    found = {}
    for start in range(0, len(ids), 40):
        params = {"per-page": 50, "select": "id,primary_location,locations",
                  "filter": "openalex_id:" + "|".join(ids[start:start + 40])}
        if key:
            params["api_key"] = key
        status, _, body, _ = pdfs.http_get(API + "?" + urllib.parse.urlencode(params))
        if status != 200:
            raise SystemExit(f"OpenAlex respondió HTTP {status}")
        for work in json.loads(body)["results"]:
            places = [work.get("primary_location") or {}] + (work.get("locations") or [])
            for place in places:
                source = (place or {}).get("source")
                if source and source.get("type") != "repository":
                    found[work["id"].rsplit("/", 1)[1]] = (source.get("type") or "sin dato",
                                                          source.get("issn_l") or "")
                    break
    return found


def run(data_dir=DATA_DIR, key=None):
    data_dir = Path(data_dir)
    with open(data_dir / "citas.csv", newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if not is_preprint(r)]
    jcr, icore = load_jcr(data_dir / "jcr_revistas.csv"), load_icore(data_dir / "icore2026.csv")
    scimago_file = next(iter(sorted(data_dir.glob("scimagojr*.csv"))), None)
    scimago = load_scimago(scimago_file) if scimago_file else {}
    sources = fetch_sources(rows, key)
    out = []
    for r in rows:
        kind, issn = sources.get(r["openalex"].rsplit("/", 1)[-1], ("sin dato", ""))
        out.append(classify(r, kind, issn, jcr, icore, scimago))
    out.sort(key=lambda r: (["pasa", "revisar", "no pasa"].index(r["decision"]), -int(r["citas"] or 0)))
    with open(data_dir / "calidad.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(out)
    return out


def main():
    from protoV3 import load_env

    load_env()
    out = run(key=os.environ.get("OPENALEX_API_KEY"))
    from collections import Counter

    print(f"Artículos publicados: {len(out)}")
    for name, n in Counter(r["decision"] for r in out).most_common():
        print(f"  {name:>8}: {n}")
    print(f"Tabla: {DATA_DIR / 'calidad.csv'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
