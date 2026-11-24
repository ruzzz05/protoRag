"""Búsqueda híbrida: BM25 + coseno, fusionados con RRF."""
import json
import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from config import EMBED_MODEL, EMBED_QUERY_PREFIX, INDEX_DIR, LM_API_KEY, LM_BASE_URL
from index_meta import check_meta

STOPWORDS = set("the a an of and or in on for to is are be by with as at from that this we it its "
                "can such which these those there then thus let where when".split())
TOKEN_RE = re.compile(r"[a-z][a-z0-9]+")
RRF_K = 60
BM25_K1, BM25_B = 1.5, 0.75


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class Index:
    def __init__(self, index_dir=INDEX_DIR):
        self.records = json.loads((index_dir / "records.json").read_text(encoding="utf-8"))
        vec_path = index_dir / "vectors.npy"
        self.vectors = np.load(vec_path) if vec_path.exists() else None

        warnings, dense_ok = check_meta(
            index_dir, len(self.records),
            None if self.vectors is None else self.vectors.shape[0])
        for w in warnings:
            print(f"AVISO: {w}", file=sys.stderr)
        if not dense_ok:
            self.vectors = None

        # BM25: índice invertido term -> [(doc, tf)]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(len(self.records), dtype=np.float32)
        for i, r in enumerate(self.records):
            toks = tokenize(r["embed_text"])
            self.doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 1.0
        self._client = None

    def _bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.records), dtype=np.float32)
        n = len(self.records)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc, tf in plist:
                norm = BM25_K1 * (1 - BM25_B + BM25_B * self.doc_len[doc] / self.avgdl)
                scores[doc] += idf * tf * (BM25_K1 + 1) / (tf + norm)
        return scores

    def _embed_query(self, query: str) -> np.ndarray:
        from openai import OpenAI
        if self._client is None:
            self._client = OpenAI(base_url=LM_BASE_URL, api_key=LM_API_KEY)
        resp = self._client.embeddings.create(model=EMBED_MODEL, input=[EMBED_QUERY_PREFIX + query])
        v = np.asarray(resp.data[0].embedding, dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    def search(self, query: str, k: int = 6, arxiv: str | None = None,
               types: set[str] | None = None, pool: int = 50) -> list[dict]:
        allowed = np.ones(len(self.records), dtype=bool)
        for i, r in enumerate(self.records):
            if arxiv and r["arxiv_id"] != arxiv:
                allowed[i] = False
            if types and r["type"] not in types:
                allowed[i] = False

        ranked_lists = []
        lex = np.where(allowed, self._bm25(query), -np.inf)
        ranked_lists.append(np.argsort(-lex)[:pool])

        qvec = None
        if self.vectors is not None:
            qvec = self._embed_query(query)
            dense = np.where(allowed, self.vectors @ qvec, -np.inf)
            ranked_lists.append(np.argsort(-dense)[:pool])

        fused: dict[int, float] = defaultdict(float)
        for lst in ranked_lists:
            for rank, idx in enumerate(lst):
                if np.isfinite(lex[idx]) or (self.vectors is not None and allowed[idx]):
                    fused[int(idx)] += 1.0 / (RRF_K + rank + 1)

        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for i, s in top:
            hit = {**self.records[i], "rrf": s, "cos": None}
            if self.vectors is not None:
                hit["cos"] = float(self.vectors[i] @ qvec)
            out.append(hit)
        return out
