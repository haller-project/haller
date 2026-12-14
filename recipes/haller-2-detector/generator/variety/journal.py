"""Log of the variety factors actually drawn by the synthetic data generators.

Generators call `record` (scalar value for the page) and `append_value` (one value per word, per line, per object)
at the point where the value is drawn or realised. The log consumes no random draw: a batch produced with or without
the log is bit-for-bit identical. Outside an open page (`open_page`), the calls do nothing.

Format: one JSON line per page or image, in batch order, written next to the batch:
  NPZ batch -> <batch>.variety.jsonl ;  benchmark directory -> <directory>/variety.jsonl.
Each line: {"i": index, "gen": generator, factor: value | [values], ...}. Factor names are those of the registry
(registry.json in this package); a factor missing from the registry is kept and reported by the audit.

    from variety import journal as J
    J.open_page("pages", i)                   # start of page
    J.record("rotation_deg", ang)             # page value (the last one written wins)
    J.append_value("number_word_gap_h", g)    # one more value for the page
    line = J.close_page()                     # page dict, log reset
"""
import json
import os

import numpy as np

_page = None


def open_page(gen, i):
    global _page
    _page = {"i": int(i), "gen": gen}


def reopen_page():
    """Resets the current page (failed attempt of a generator that restarts the same page)."""
    if _page is not None:
        open_page(_page["gen"], _page["i"])


def active():
    return _page is not None


def _py(v):
    if isinstance(v, (np.floating, float)):
        return round(float(v), 5)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return [_py(x) for x in v]
    return v


def record(factor, value):
    if _page is not None:
        _page[factor] = _py(value)


def append_value(factor, value):
    if _page is not None:
        _page.setdefault(factor, []).append(_py(value))


def close_page():
    global _page
    p, _page = _page, None
    return p


def log_path(shard):
    """Path of the log of a batch (NPZ file or benchmark directory)."""
    if os.path.isdir(shard):
        return os.path.join(shard, "variety.jsonl")
    return shard + ".variety.jsonl"


class LogWriter:
    """Writes the log lines of a batch, one page at a time."""
    def __init__(self, shard, config=None):
        self.f = open(log_path(shard), "w")
        if config is not None:
            self.f.write(json.dumps({"config": config}, ensure_ascii=False) + "\n")

    def write(self, line):
        if line is not None:
            self.f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def close(self):
        self.f.close()


def read_log(shard):
    """(config, lines) of the log of a batch."""
    config, lines = None, []
    with open(log_path(shard)) as f:
        for l in f:
            d = json.loads(l)
            if "config" in d and "i" not in d:
                config = d["config"]
            else:
                lines.append(d)
    return config, lines


# ---------- measurements on the clean ink (before the photo step), without random draws ----------

def inner_gaps(m, height, threshold=128, min_ink=1):
    """Gaps between the letters of a word: list of the widths of the inner empty column runs (relative to `height`).

    m: word image (255 = paper). A column is empty if it has fewer than `min_ink` ink pixels.
    """
    m = np.asarray(m)
    if m.ndim != 2 or m.size == 0 or height <= 0:
        return []
    col = (m < threshold).sum(0) >= min_ink
    xs = np.nonzero(col)[0]
    if len(xs) < 2:
        return []
    c = col[xs[0]:xs[-1] + 1]
    runs, n = [], 0
    for v in c:
        if v:
            if n:
                runs.append(n)
            n = 0
        else:
            n += 1
    return [r / height for r in runs]


def shard_config(generator, files_, variables):
    """Configuration signature of a batch: sha256 of the generator sources and of the environment variables."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(files_, key=os.path.basename):   # order independent of the path form (host)
        h.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    env = {k: os.environ[k] for k in sorted(set(variables)) if k in os.environ}
    h.update(json.dumps(env, sort_keys=True).encode())
    return {"generator": generator, "sources": sorted(os.path.basename(f) for f in files_), "env": env,
            "signature": h.hexdigest()[:16]}
