"""Proyecta los vectores del indice a 2D (t-SNE) y genera un HTML interactivo."""
import json
from pathlib import Path

import numpy as np
import plotly.express as px
from sklearn.manifold import TSNE

IDX = Path(__file__).parent / "index"
OUT = Path(__file__).parent / "embeddings.html"

vec = np.load(IDX / "vectors.npy")
rec = json.loads((IDX / "records.json").read_text(encoding="utf-8"))

xy = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca",
          random_state=0).fit_transform(vec)

papers = [f"{r['arxiv_id']} {r['title'][:45]}" for r in rec]
fig = px.scatter(
    x=xy[:, 0], y=xy[:, 1], color=papers, symbol=[r["type"] for r in rec],
    hover_name=[f"{r['arxiv_id']} | {r['type']} | {r['label']}" for r in rec],
    hover_data={"texto": [r["text"][:200].replace("\n", " ") for r in rec]},
    title=f"Embeddings del indice ({len(rec)} chunks, 768D -> 2D con t-SNE)",
    labels={"x": "", "y": "", "color": "paper", "symbol": "tipo"},
)
fig.update_traces(marker=dict(size=7, opacity=0.8))
fig.update_layout(xaxis_visible=False, yaxis_visible=False, height=800)
fig.write_html(OUT)
print("OK", OUT)
