"""Write the standalone viewer: index.html, data.js and texts/*.js.

The data files are JavaScript that assigns gzipped JSON (as base64) to a global, so the page
loads them with <script> tags and works from file:// as well as from any static web server.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import shutil
from importlib import resources
from pathlib import Path

import numpy as np

CHUNK_CHARS = 1_500_000  # full text per lazily loaded file (before compression)


def _pack(obj) -> str:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")


def snippet_length(n: int) -> int:
    """Preview length shown on hover: 240 characters for small corpora, down to 100 for large ones,
    so the always-loaded data file stays around 3 MB of preview text."""
    return int(np.clip(3_000_000 / max(n, 1), 100, 240))


def _snippet(t: str, k: int) -> str:
    return t if len(t) <= k else t[:k].rsplit(" ", 1)[0] + "…"


def spatial_chunks(cell: np.ndarray, width: int, height: int, lengths: np.ndarray) -> list[np.ndarray]:
    """Split documents into files of about CHUNK_CHARS each, grouped by grid tile, so that
    reading neighboring abstracts usually needs only one file."""
    n_chunks = max(1, math.ceil(lengths.sum() / CHUNK_CHARS))
    if n_chunks == 1:
        return [np.arange(len(cell))]
    side = max(1, math.ceil(math.sqrt(width * height / n_chunks)))
    gx, gy = cell % width, cell // width
    tiles_x = math.ceil(width / side)
    tile = (gy // side) * tiles_x + np.where((gy // side) % 2 == 0, gx // side, tiles_x - 1 - gx // side)
    order = np.lexsort((gx, gy, tile))
    cum = np.cumsum(lengths[order])
    bounds = np.searchsorted(cum, np.arange(1, n_chunks) * cum[-1] / n_chunks)
    return [c for c in np.split(order, bounds) if len(c)]


def write_site(out: Path, *, title: str, description: str, table, layout, levels, model: str, projection: str):
    out = Path(out)
    (out / "texts").mkdir(parents=True, exist_ok=True)
    for old in (out / "texts").glob("*.js"):
        old.unlink()

    n = len(table.texts)
    lengths = np.array([len(t) for t in table.texts])
    chunks = spatial_chunks(layout.cell, layout.width, layout.height, lengths)
    chunk_of = np.empty(n, np.int32)
    for c, docs in enumerate(chunks):
        chunk_of[docs] = c
    k = snippet_length(n)

    def clean(values):
        return [None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v for v in values]

    data = {
        "title": title,
        "description": description,
        "source": table.source,
        "model": model,
        "projection": projection,
        "n": n,
        "width": layout.width,
        "height": layout.height,
        "cell": layout.cell.tolist(),
        "id": table.ids,
        "snippet": [_snippet(t, k) for t in table.texts],
        "words": [len(t.split()) for t in table.texts],
        "disp": np.round(layout.displacement, 2).tolist(),
        "fields": [{"name": f.name, "kind": f.kind, "values": clean(f.values), "categories": f.categories}
                   for f in table.fields],
        "topics": [{"name": lv.name, "labels": lv.labels.tolist(), "names": lv.names, "parent": lv.parent}
                   for lv in levels],
        "chunks": len(chunks),
        "chunkOf": chunk_of.tolist(),
    }
    (out / "data.js").write_text(f'window.TEXTGRID_DATA="{_pack(data)}";\n')
    for c, docs in enumerate(chunks):
        body = _pack({"docs": docs.tolist(), "texts": [table.texts[i] for i in docs]})
        (out / "texts" / f"{c:03d}.js").write_text(f'(window.TEXTGRID_TEXTS||={{}})[{c}]="{body}";\n')
    shutil.copyfile(resources.files("textgrid") / "viewer" / "index.html", out / "index.html")
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return len(chunks), total
