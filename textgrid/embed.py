"""Document embeddings: load precomputed vectors or compute them, with a per-text cache."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_precomputed(path, n: int, ids: list[str] | None = None, ids_path=None) -> np.ndarray:
    """Vectors from a .npy file, matched to rows by an ids file (one id per line) or by order."""
    emb = np.load(path).astype(np.float32)
    if ids_path is None:
        sidecar = Path(str(path) + ".ids")
        ids_path = sidecar if sidecar.exists() else None
    if ids_path is not None:
        emb_ids = [line.strip() for line in open(ids_path, encoding="utf-8")]
        if len(emb_ids) != len(emb):
            raise SystemExit(f"{ids_path} has {len(emb_ids)} ids but {path} has {len(emb)} vectors")
        where = {i: k for k, i in enumerate(emb_ids)}
        missing = [i for i in ids if i not in where]
        if missing:
            raise SystemExit(f"{len(missing)} documents have no embedding in {path}, e.g. {missing[:3]}")
        return emb[[where[i] for i in ids]]
    if len(emb) != n:
        raise SystemExit(f"{path} has {len(emb)} vectors for {n} documents; give an ids file to match them up")
    return emb


def _keys(texts, model):
    return np.array([np.frombuffer(hashlib.blake2b(f"{model}\0{t}".encode(), digest_size=16).digest(), np.uint8)
                     for t in texts]).reshape(len(texts), 16)


def compute(texts: list[str], model: str = DEFAULT_MODEL, cache_dir=None, batch_size: int = 64) -> np.ndarray:
    """Embed ``texts`` with a sentence-transformers model.

    Vectors are cached by (model, text) in ``cache_dir``, so re-running on the same or an
    overlapping corpus (a subset, an edited file) only embeds texts it has not seen.
    """
    cache_dir = Path(cache_dir or Path.home() / ".cache" / "textgrid")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / (re.sub(r"[^\w.-]+", "_", model) + ".npz")
    keys = _keys(texts, model)
    known_keys = np.zeros((0, 16), np.uint8)
    known_vecs = None
    if cache_file.exists():
        with np.load(cache_file) as z:
            known_keys, known_vecs = z["keys"], z["vecs"]
    index = {k.tobytes(): i for i, k in enumerate(known_keys)}
    rows = [index.get(k.tobytes(), -1) for k in keys]
    todo = sorted({i for i, r in enumerate(rows) if r < 0}, key=lambda i: len(texts[i]))
    if todo:
        # one vector per distinct missing text
        uniq, first = {}, []
        for i in todo:
            if keys[i].tobytes() not in uniq:
                uniq[keys[i].tobytes()] = len(first)
                first.append(i)
        print(f"embedding {len(first)} new texts with {model} "
              f"({len(texts) - len(todo)} found in cache)", file=sys.stderr)
        from sentence_transformers import SentenceTransformer

        enc = SentenceTransformer(model)
        new = enc.encode([texts[i] for i in first], batch_size=batch_size, show_progress_bar=len(first) > 2000,
                         convert_to_numpy=True).astype(np.float32)
        base = len(known_keys)
        known_keys = np.concatenate([known_keys, keys[first]])
        known_vecs = new if known_vecs is None else np.concatenate([known_vecs, new])
        for i in todo:
            rows[i] = base + uniq[keys[i].tobytes()]
        tmp = cache_file.with_suffix(".tmp.npz")
        np.savez(tmp, keys=known_keys, vecs=known_vecs)
        tmp.replace(cache_file)
    else:
        print(f"all {len(texts)} embeddings found in cache ({cache_file})", file=sys.stderr)
    return known_vecs[rows]
