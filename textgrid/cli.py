"""Command line: ``textgrid INPUT -o OUTDIR``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import embed, export, layout, table


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="textgrid",
        description="Lay out a collection of texts on a grid by similarity and write a standalone web viewer.",
        epilog="Input is a tab-separated file (or .csv) with one document per line. By default the column with "
               "the longest values is the text, the first column is the id, and every other column becomes a "
               "metadata field you can color by.")
    p.add_argument("input", type=Path, help="tab-separated (or .csv) file, one document per line")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: <input name>_grid)")
    p.add_argument("--title", help="page title (default: from the file name)")
    p.add_argument("--description", default="", help="one or two sentences shown under the title")
    g = p.add_argument_group("columns")
    g.add_argument("--columns", help="comma-separated column names, for a file without a header row "
                                     "(e.g. id,year,text)")
    hg = g.add_mutually_exclusive_group()
    hg.add_argument("--header", dest="header", action="store_true", default=None, help="first line names the columns")
    hg.add_argument("--no-header", dest="header", action="store_false", help="first line is a document")
    g.add_argument("--text-col", help="name of the text column")
    g.add_argument("--id-col", help="name of the id column")
    e = p.add_argument_group("embeddings")
    e.add_argument("--embeddings", type=Path, help=".npy file of precomputed vectors (default: compute them)")
    e.add_argument("--embedding-ids", type=Path,
                   help="ids for --embeddings, one per line (default: <embeddings>.ids if present, else row order)")
    e.add_argument("--model", default=embed.DEFAULT_MODEL, help=f"sentence-transformers model (default: {embed.DEFAULT_MODEL})")
    e.add_argument("--cache-dir", type=Path, help="embedding cache (default: ~/.cache/textgrid)")
    a = p.add_argument_group("layout")
    a.add_argument("--topics", help="clusters per topic level, coarse first, e.g. 12,40 or 20 (default: from corpus size)")
    a.add_argument("--sample", type=int, help="use a random subset of this many documents")
    a.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    step = lambda msg: print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", file=sys.stderr)

    tab = table.read_table(args.input, columns=args.columns.split(",") if args.columns else None,
                           header=args.header, text_col=args.text_col, id_col=args.id_col)
    full_n = len(tab.texts)
    if args.embeddings:  # match vectors to the full table before any subsetting
        vecs = embed.load_precomputed(args.embeddings, full_n, tab.ids, args.embedding_ids)
    if args.sample:
        sub = table.subsample(tab, args.sample, args.seed)
        if args.embeddings:
            where = {i: k for k, i in enumerate(tab.ids)}
            vecs = vecs[[where[i] for i in sub.ids]]
        tab = sub
    n = len(tab.texts)
    fields = ", ".join(f"{f.name} ({f.kind})" for f in tab.fields) or "none"
    step(f"read {n} documents from {args.input.name}" + (f" (sample of {full_n})" if n < full_n else "")
         + f"; fields: {fields}")
    tab.texts, fixed, damaged = table.repair_encoding(tab.texts)
    if damaged:
        step(f"repaired encoding: {fixed} of {damaged} damaged words restored from spellings elsewhere in the corpus")

    if not args.embeddings:
        vecs = embed.compute(tab.texts, args.model, args.cache_dir)
    model = args.embeddings.name if args.embeddings else args.model
    step(f"embeddings {vecs.shape}")

    xy, how = layout.project(vecs, args.seed)
    grid = layout.snap(xy, args.seed)
    step(f"{how} -> {grid.width}x{grid.height} grid, mean displacement {grid.displacement.mean():.1f} cells")

    sizes = [int(k) for k in args.topics.split(",")] if args.topics else None
    levels = layout.topics(vecs, tab.texts, grid.cell, grid.width, args.seed, sizes)
    for lv in levels:
        step(f"{lv.name}: {len(lv.names)} clusters, e.g. " + "; ".join(lv.names[:3]))

    out = args.out or args.input.with_name(args.input.stem + "_grid")
    title = args.title or args.input.stem.replace("_", " ").replace("-", " ").title()
    n_chunks, total = export.write_site(out, title=title, description=args.description, table=tab, layout=grid,
                                        levels=levels, model=model, projection=how)
    step(f"wrote {out}/index.html, data.js and {n_chunks} text file(s): {total / 1e6:.1f} MB")
    print(f"open {out / 'index.html'}", file=sys.stderr)


if __name__ == "__main__":
    main()
