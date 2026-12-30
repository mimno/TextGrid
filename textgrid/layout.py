"""2D projection, grid assignment and topic clusters, with settings that scale with corpus size."""

from __future__ import annotations

import re
import sys
import warnings
from dataclasses import dataclass

import numpy as np


def log(msg):
    print(msg, file=sys.stderr)


# ---- projection + grid ------------------------------------------------------------------

def umap_neighbors(n: int) -> int:
    """Neighborhood size: about sqrt(n)/2, between 5 and 30 (30 from about 3,600 documents up)."""
    return int(np.clip(round(n ** 0.5 / 2), 5, 30))


def project(emb: np.ndarray, seed: int = 0) -> tuple[np.ndarray, str]:
    """2D coordinates. UMAP from 50 documents up; PCA below that, where UMAP is unreliable."""
    n = len(emb)
    if n < 3:
        return np.c_[np.arange(n, dtype=float), np.zeros(n)], "none"
    if n < 50:
        centered = emb - emb.mean(axis=0)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        return u[:, :2] * s[:2], "pca"
    import umap

    k = umap_neighbors(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xy = umap.UMAP(n_neighbors=k, min_dist=0.1, metric="cosine", random_state=seed,
                       init="spectral" if n >= 200 else "random").fit_transform(emb)
    return xy, f"umap(n_neighbors={k})"


@dataclass
class GridLayout:
    width: int
    height: int
    cell: np.ndarray  # cell index (row-major) of each document
    displacement: np.ndarray  # distance moved from the projected point, in cells


def snap(xy: np.ndarray, seed: int = 0) -> GridLayout:
    import shufflesnap as ss

    n = len(xy)
    grid = ss.Grid.for_count(n)
    if n < 2:
        return GridLayout(grid.width, grid.height, np.arange(n), np.zeros(n))
    # the quality preset is fast enough below ~200k documents; balanced beyond that
    res = ss.assign(xy, grid, preset="quality" if n <= 200_000 else "balanced", device="cpu", seed=seed)
    disp = np.sqrt(((res.points - grid.centers[res.cell]) ** 2).sum(axis=1))
    return GridLayout(int(grid.width), int(grid.height), res.cell.astype(np.int64), disp)


# ---- topics --------------------------------------------------------------------------------

def topic_sizes(n: int) -> list[int]:
    """Cluster counts for each topic level, coarse first.

    Two nested levels when the corpus is big enough for them to differ (fine ~ sqrt(n)/3,
    broad ~ cbrt(n)/2, at most 60 and 16); one level for small corpora.
    """
    if n < 8:
        return []
    fine = int(np.clip(round(n ** 0.5 / 3), 2, 60))
    broad = int(np.clip(round(n ** (1 / 3) / 2), 2, 16))
    if fine >= 2 * broad:
        return [broad, fine]
    return [int(np.clip(round(n ** 0.5 / 2), 2, 12))]


@dataclass
class TopicLevel:
    name: str
    labels: np.ndarray
    names: list[str]
    parent: list[int] | None  # broad cluster of each fine cluster


def _kmeans(x, k, seed, weights=None):
    from sklearn.cluster import KMeans, MiniBatchKMeans

    if len(x) > 50_000:
        km = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=seed, batch_size=4096)
    else:
        km = KMeans(n_clusters=k, n_init=4, random_state=seed)
    km.fit(x, sample_weight=weights)
    return km.labels_, km.cluster_centers_


def _stop_words():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    # words common in abstracts and papers of every field, which say nothing about a topic
    boiler = """let paper papers propose proposed present presents presented show shows shown using use used uses
    based result results approach approaches method methods study studies new novel work works article argue
    argues argued examine examines explore explores discuss discusses demonstrate demonstrates provide provides
    including include includes also however furthermore moreover"""
    return sorted(ENGLISH_STOP_WORDS | set(boiler.split()))


STOP_WORDS = _stop_words()


def _label_terms(texts: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    n = len(texts)
    # drop markup that would otherwise win as "distinctive" words: LaTeX commands, URLs, HTML tags
    texts = [re.sub(r"\\[a-zA-Z]+|https?://\S+|<[^>]{1,40}>", " ", t) for t in texts]
    for min_df, max_df in [(int(np.clip(n // 2000, 2, 5)), 0.3), (1, 1.0)]:
        if n < 20:
            min_df = 1
        try:
            tf = TfidfVectorizer(stop_words=STOP_WORDS, min_df=min_df, max_df=max_df if n >= 20 else 1.0,
                                 sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
            X = tf.fit_transform(texts)
            return X, np.array(tf.get_feature_names_out())
        except ValueError:  # vocabulary empty after pruning
            continue
    return None, None


def _distinct_terms(scores, vocab, k=4):
    """Top terms, skipping near-duplicates such as plurals of a term already chosen."""
    out = []
    for i in np.argsort(-scores):
        w = vocab[i]
        stem = w.rstrip("s")
        if any(o.rstrip("s") == stem or o.startswith(w) or w.startswith(o) for o in out):
            continue
        out.append(w)
        if len(out) == k:
            break
    return out


def topics(emb: np.ndarray, texts: list[str], cell: np.ndarray, width: int, seed: int = 0,
           sizes: list[int] | None = None) -> list[TopicLevel]:
    n = len(emb)
    sizes = topic_sizes(n) if sizes is None else [k for k in sizes if 2 <= k < n]
    if not sizes:
        return []
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    # each level clusters the documents directly (grouping fine clusters into broad ones gave
    # noticeably muddier broad topics); fine topics are then assigned to the broad topic most
    # of their documents belong to, for shading and legend grouping
    labels = [_kmeans(x, k, seed)[0] for k in sizes]

    gx, gy = cell % width, cell // width
    X, vocab = _label_terms(texts)
    overall = np.asarray(X.mean(axis=0)).ravel() if X is not None else None
    levels = []
    for lev, lab in enumerate(labels):
        k = lab.max() + 1
        # number clusters in reading order of their grid position so ids are stable and local
        cy = np.array([gy[lab == c].mean() for c in range(k)])
        cx = np.array([gx[lab == c].mean() for c in range(k)])
        band = max(1.0, (cell.max() // width + 1) / 4)
        order = np.lexsort((cx, np.floor(cy / band)))
        remap = np.empty(k, int)
        remap[order] = np.arange(k)
        lab = remap[lab]
        names = []
        for c in range(k):
            if X is None:
                names.append(f"cluster {c + 1}")
                continue
            score = np.asarray(X[lab == c].mean(axis=0)).ravel() - overall
            names.append(", ".join(_distinct_terms(score, vocab)))
        levels.append(TopicLevel("", lab, names, None))
    if len(levels) == 2:
        broad, fine = levels
        k = len(fine.names)
        fine.parent = [int(np.bincount(broad.labels[fine.labels == c]).argmax()) for c in range(k)]
        broad.name, fine.name = "Broad topic", "Fine topic"
    else:
        levels[0].name = "Topic"
    return levels
