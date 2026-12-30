"""Read a delimited text file and work out which column is which."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_CATEGORIES = 15  # categorical fields keep this many values; the rest become "Other"
MAX_ORDINAL_VALUES = 60  # integer fields with at most this many distinct values get one legend entry each


@dataclass
class Field:
    """A metadata column. ``kind`` decides how the viewer colors and filters it.

    categorical: a few repeated labels (top values kept, the rest "Other")
    ordinal:     integers with few distinct values, e.g. a year
    numeric:     other numbers, shown on a continuous ramp
    label:       mostly unique strings (e.g. a title); shown in previews, not used for color
    """

    name: str
    kind: str
    values: list
    categories: list = field(default_factory=list)
    raw: list | None = None  # original strings of a categorical field, so subsets can recount


@dataclass
class Table:
    ids: list[str]
    texts: list[str]
    fields: list[Field]
    source: str


def _unquote(v: str) -> str:
    """Undo CSV-style quoting of a whole field: a field wrapped in double quotes, with inner
    quotes doubled, becomes the plain text."""
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"' and '"' not in v[1:-1].replace('""', ""):
        return v[1:-1].replace('""', '"')
    return v


def _read_rows(path: Path, sep: str) -> list[list[str]]:
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        if sep == "\t":
            return [[_unquote(c) for c in line.rstrip("\r\n").split("\t")] for line in f if line.strip()]
        return [r for r in csv.reader(f, delimiter=sep) if any(c.strip() for c in r)]


def _looks_like_header(first: list[str], rest: list[list[str]], text_col: int) -> bool:
    if not rest:
        return False
    med = np.median([len(r[text_col]) for r in rest[:500] if len(r) > text_col] or [0])
    head = first[text_col] if len(first) > text_col else ""
    words_ok = all(re.fullmatch(r"[\w .\-/()#]{1,40}", c.strip() or "x") for c in first)
    return words_ok and len(head) < max(30, 0.1 * med)


def _parse_number(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def _make_field(name: str, raw: list[str]) -> Field:
    vals = [v.strip() for v in raw]
    present = [v for v in vals if v]
    nums = [_parse_number(v) for v in present]
    if present and all(n is not None for n in nums):
        is_int = all(float(n).is_integer() for n in nums)
        parsed = [_parse_number(v) if v else None for v in vals]
        if is_int and len(set(nums)) <= MAX_ORDINAL_VALUES:
            return Field(name, "ordinal", [None if p is None else int(p) for p in parsed])
        return Field(name, "numeric", parsed)
    counts = Counter(present)
    if len(counts) > max(50, 0.5 * len(present)):
        return Field(name, "label", vals)
    top = [c for c, _ in counts.most_common(MAX_CATEGORIES)]
    cats = top + (["Other"] if len(counts) > len(top) else [])
    index = {c: i for i, c in enumerate(top)}
    other = len(top)
    codes = [index.get(v, other) if v else None for v in vals]
    return Field(name, "categorical", codes, cats, vals)


def read_table(path, columns: list[str] | None = None, header: bool | None = None, text_col: str | None = None,
               id_col: str | None = None, sep: str | None = None) -> Table:
    """Read ``path`` into a Table.

    The text column is the one with the longest values unless ``text_col`` names it; the id
    column is the first column (or ``id_col``), or a row number when there is only one column.
    Lines with more fields than expected have the extras joined back into the text column,
    since texts sometimes contain the delimiter.
    """
    path = Path(path)
    if sep is None:
        sep = "," if path.suffix.lower() == ".csv" else "\t"
    rows = _read_rows(path, sep)
    if not rows:
        raise SystemExit(f"{path}: no rows")
    width = Counter(len(r) for r in rows[:2000]).most_common(1)[0][0]

    sample = [r for r in rows[1:2000] if len(r) == width] or rows[:1]
    avg_len = [np.mean([len(r[c]) for r in sample]) for c in range(width)]
    tcol = int(np.argmax(avg_len))

    if header is None:
        header = columns is None and _looks_like_header(rows[0], rows[1:], tcol)
    names = [c.strip() for c in rows[0]][:width] if header else None
    if header:
        rows = rows[1:]
    if columns:
        if len(columns) != width:
            raise SystemExit(f"--columns names {len(columns)} columns but the file has {width}")
        names = columns
    if names is None:
        names = [f"field{i}" for i in range(width)]
        names[tcol] = "text"
        if width > 1 and tcol != 0:
            names[0] = "id"
    if len(names) < width:
        names += [f"field{i}" for i in range(len(names), width)]

    def col(name, default):
        if name is None:
            return default
        if name not in names:
            raise SystemExit(f"column {name!r} not found; columns are {names}")
        return names.index(name)

    tcol = col(text_col, tcol)
    icol = col(id_col, 0 if width > 1 and tcol != 0 else None)

    fixed, skipped = [], 0
    for r in rows:
        if len(r) > width:  # delimiter inside the text: rejoin the overflow into the text column
            extra = len(r) - width
            r = r[:tcol] + [sep.join(r[tcol:tcol + extra + 1])] + r[tcol + extra + 1:]
        if len(r) < width or not r[tcol].strip():
            skipped += 1
            continue
        fixed.append(r)
    if skipped:
        print(f"skipped {skipped} rows that were short or had no text", file=sys.stderr)

    texts = [re.sub(r"\s+", " ", r[tcol]).strip() for r in fixed]
    ids = [r[icol].strip() for r in fixed] if icol is not None else [str(i + 1) for i in range(len(fixed))]
    fields = [_make_field(names[c], [r[c] for r in fixed]) for c in range(width) if c not in (tcol, icol)]
    return Table(ids, texts, fields, path.name)


def subsample(table: Table, n: int, seed: int = 0) -> Table:
    """A random subset of ``n`` rows, in their original order (for testing at different sizes)."""
    if n >= len(table.texts):
        return table
    keep = np.sort(np.random.default_rng(seed).choice(len(table.texts), n, replace=False))

    def pick(f: Field) -> Field:
        vals = [f.values[i] for i in keep]
        if f.kind != "categorical":
            return Field(f.name, f.kind, vals, f.categories)
        # recount on the subset so the kept categories are the subset's most common ones
        return _make_field(f.name, [f.raw[i] for i in keep])

    return Table([table.ids[i] for i in keep], [table.texts[i] for i in keep], [pick(f) for f in table.fields],
                 table.source)


def repair_encoding(texts: list[str]) -> tuple[list[str], int, int]:
    """Repair characters lost in an earlier encoding step (stored as U+FFFD, e.g. "M\ufffdxico").

    A damaged word is restored when a spelling with an accented letter in that position occurs
    elsewhere in the corpus; lost curly quotes and apostrophes are restored by context; anything
    left becomes "?". Returns (texts, words restored, damaged words).
    """
    if not any("\ufffd" in t for t in texts):
        return texts, 0, 0
    vocab = Counter(w for t in texts for w in re.findall(r"\w+", t))
    cands = "éáíóúñãõçèàêâôüöäëïōūāīœßłńśźżčšžğış"
    fixed = total = 0

    def fix_word(m):
        nonlocal fixed, total
        w = m.group(0)
        if "\ufffd" not in w:
            return w
        total += 1
        if w.count("\ufffd") == 1:
            best = max((w.replace("\ufffd", c) for c in cands), key=lambda v: vocab.get(v, 0))
            if vocab.get(best, 0) > 0:
                fixed += 1
                return best
        return w

    def punct(t):
        t = re.sub(r"(?<=[A-Za-z])\ufffd(?=(s|t|ll|re|ve|d|m)\b)", "’", t)
        t = re.sub(r"(^|(?<=[\s(\[]))\ufffd(?=\S)", "“", t)
        t = re.sub(r"(?<=\S)\ufffd(?=[\s.,;:)\]]|$)", "”", t)
        return re.sub(r"(?<=\s)\ufffd(?=\s)", "–", t)

    out = [punct(re.sub(r"[\w\ufffd]+", fix_word, t)).replace("\ufffd", "?") if "\ufffd" in t else t for t in texts]
    return out, fixed, total
