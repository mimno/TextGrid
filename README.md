# TextGrid
Organize text documents in a grid format based on semantic similarity.

TextGrid reads a file of texts, embeds them, and gives each text its own cell in a grid so that
similar texts sit next to each other. The result is a standalone web viewer: a folder you can
open from disk or copy to any static web server.

**Example:** [21,852 arXiv abstracts](https://mimno.github.io/TextGrid-arxiv/)
([source](https://github.com/mimno/TextGrid-arxiv)).

- **Color by** topic (one or two levels of clusters, labeled with distinctive words), any
  metadata column in your file, search matches, text length, or how far each text had to move
  to get a cell.
- **Read** by hovering for a preview, clicking for the full text, and stepping to neighboring
  cells with the arrow keys. Zoomed in far enough, cells show their own text.
- **Filter** by integer columns such as year, or by clicking a legend entry.

## Pipeline

1. Embed each text with a [sentence-transformers](https://www.sbert.net) model
   (default `all-MiniLM-L6-v2`), or load precomputed vectors.
2. Project to 2D with [UMAP](https://umap-learn.readthedocs.io) (cosine distance).
3. Snap the points to a grid with [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap),
   one text per cell, keeping points as close as possible to where UMAP put them.
4. Cluster with k-means and label each cluster with its most distinctive TF-IDF terms.

## Usage

```bash
uv sync
uv run textgrid corpus.tsv -o corpus_grid --title "My Corpus"
open corpus_grid/index.html
```

### Input

A tab-separated file (or `.csv`) with one text per line. By default:

- the column with the longest values is the text;
- the first column is the id;
- every other column is a metadata field. Its type is inferred from the values. Integers with
  few distinct values, such as years, get a color ramp and a range filter. Repeated labels get
  categorical colors, with the 15 most common kept and the rest grouped as "Other". Other numbers
  get a ramp. Mostly unique strings, such as titles, appear in previews.

A header row is detected automatically. For a file without one, name the columns:

```bash
uv run textgrid arxiv_abstracts.tsv --columns id,category,text
uv run textgrid aha.txt --columns url,year,text --embeddings embeddings.npy
```

| option | |
|---|---|
| `--columns a,b,c` | column names for a file without a header row |
| `--header` / `--no-header` | override header detection |
| `--text-col`, `--id-col` | choose the text and id columns by name |
| `--embeddings FILE.npy` | precomputed vectors, matched to rows by `FILE.npy.ids` (one id per line) if present, otherwise by row order |
| `--model NAME` | sentence-transformers model used to compute embeddings |
| `--topics 12,40` | clusters per topic level, coarse first; one number for a single level |
| `--sample N` | lay out a random subset of N texts, which is useful for trying settings |
| `--title`, `--description` | text shown at the top of the viewer |

Computed embeddings are cached in `~/.cache/textgrid`, keyed by model and text, so re-running on
the same corpus, a subset, or an edited file only embeds texts it has not seen. Use `--cache-dir`
to change the location.

### Corpus size

Settings scale with the number of texts. Here is what that gives on random subsets of the
included arXiv sample:

| texts | grid | 2D layout | topics | text files | output |
|---:|---|---|---|---:|---:|
| 20 | 5×4 | PCA | 2 | 1 | 0.1 MB |
| 100 | 10×10 | UMAP, 5 neighbors | 5 | 1 | 0.1 MB |
| 1,000 | 32×32 | UMAP, 16 neighbors | 5 broad, 11 fine | 1 | 0.7 MB |
| 5,000 | 71×71 | UMAP, 30 neighbors | 9 broad, 24 fine | 4 | 3.4 MB |
| 21,852 | 148×148 | UMAP, 30 neighbors | 14 broad, 49 fine | 18 | 13.5 MB |

- **Topics:** fine topics number about √n / 3 (at most 60) and broad topics about ∛n / 2 (at most
  16). Below roughly 600 texts there is a single level.
- **Data files:** the viewer loads one small data file up front. Full texts load on demand, in
  files of about 1.5 MB grouped by grid region, so reading nearby texts rarely needs a new file.
  Hover previews get shorter as the corpus grows, to keep the up-front file small.
- **Drawing:** the grid is drawn as one image with a pixel per cell, so panning and zooming stay
  smooth however many texts there are.

## Output

```
corpus_grid/
  index.html
  data.js          layout, metadata, topics, previews
  texts/000.js …   full texts, loaded when needed
```

The data files are gzipped JSON wrapped in JavaScript, so the page works without a server. To
share it, copy the whole folder, for example `rsync -avz corpus_grid/ server:/var/www/grid/`.

On macOS, a browser opening the page from `~/Documents`, `~/Desktop` or `~/Downloads` may be
allowed to read `index.html` but not the files beside it. If the page says it could not load the
data, move the folder elsewhere, serve it over http, or give the browser access under
System Settings → Privacy & Security → Files and Folders.
