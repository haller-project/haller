"""Variety audit of a batch of synthetic data.

    python -m variety.audit BATCH [--registry R] [--extremes N] [--no-sheets]
    python -m variety.audit validate BATCH --by WHO --note "what was examined and judged"

BATCH: NPZ batch (log <batch>.variety.jsonl alongside) or benchmark directory (variety.jsonl, ground_truth.json, images).

Audit: for each factor of the registry (registry.json in this package) produced by the generator of the batch:
  - quantiles (median, p90, p99, max) and histogram, compared with the real statistics of the registry;
  - alerts: share of values outside the plausible range beyond the tolerance, share of rare cases beyond the
    maximum allowed share, category proportions outside their allowed intervals;
  - contact sheets of the pages at the extremes of each factor (the N most extreme and a few medians, value shown);
    for the gaps between letters of a benchmark, crops of the words with the largest gaps measured on the image.
Outputs next to the batch: <batch>.audit.json, <batch>.audit.md, <batch>.audit/ (contact sheets). Status "pass" if
there is no blocking alert.

Validation: `validate` records the configuration of the batch (signature: generator sources and environment
variables) in validations.json in this package, after the contact sheets have been reviewed by a person or a session.
A batch is admitted to training if its audit is "pass", if the audit covers this exact file (sha256) and if its
configuration is validated.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from variety import journal as J  # noqa: E402

REGISTRY = os.path.join(HERE, "registry.json")
VALIDATIONS = os.path.join(HERE, "validations.json")


def sha256(path_, bloc=1 << 22):
    h = hashlib.sha256()
    with open(path_, "rb") as f:
        while True:
            b = f.read(bloc)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit_paths(shard):
    if os.path.isdir(shard):
        return os.path.join(shard, "audit.json"), os.path.join(shard, "audit.md"), os.path.join(shard, "audit")
    return shard + ".audit.json", shard + ".audit.md", shard + ".audit"


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    q = np.percentile(x, [1, 5, 50, 90, 95, 99])
    return dict(n=int(len(x)), min=round(float(x.min()), 4), q01=round(q[0], 4), q05=round(q[1], 4),
                q50=round(q[2], 4), q90=round(q[3], 4), q95=round(q[4], 4), q99=round(q[5], 4),
                max=round(float(x.max()), 4), mean=round(float(x.mean()), 4))


def keep_line(line, selector):
    for k, vals in (selector or {}).items():
        if str(line.get(k)) not in [str(v) for v in vals]:
            return False
    return True


def values(lines, name, f):
    """[(value, line index)] of the factor, filtered pages; lists (one value per word) are flattened."""
    out = []
    transf = f.get("transformation")
    for j, l in enumerate(lines):
        if f.get("field", name) not in l:   # filtered factor (relative_word_size_capitals...): read from its field
            continue
        if not keep_line(l, f.get("selector")):
            continue
        v = l.get(f.get("field", name))
        vs = v if isinstance(v, list) else [v]
        for x in vs:
            if x is None or isinstance(x, (str, dict)):
                continue
            x = float(x)
            if transf == "abs":
                x = abs(x)
            elif transf == "deviation_90":   # deviation from the nearest multiple of 90°
                x = abs(((x + 45) % 90) - 45)
            out.append((x, j))
    return out


def margin(p, n):
    """Sampling margin (2 binomial standard deviations) on a share p estimated over n values; zero if p = 0:
    a value outside a zero-tolerance range is always an alert."""
    return 0.0 if p <= 0 or n <= 0 else 2 * (p * (1 - p) / n) ** 0.5


def check_numeric(name, f, vals):
    x = np.array([v for v, _ in vals], float)
    s = stats(x)
    alerts = []
    if len(x) == 0:
        return s, alerts
    lo, hi = f.get("range", [None, None])
    outside = np.zeros(len(x), bool)
    if lo is not None:
        outside |= x < lo
    if hi is not None:
        outside |= x > hi
    p_outside = float(outside.mean())
    s["out_of_range_share"] = round(p_outside, 5)
    tol = f.get("max_out_of_range_share", 0.0)
    if p_outside > tol + margin(tol, len(x)):
        alerts.append(dict(factor=name, severity="blocking",
                            text=f"{p_outside:.2%} of values outside the plausible range [{lo}, {hi}] "
                                  f"(tolerance {tol:.2%}); max {x.max():.3g}, min {x.min():.3g}"))
    for r in f.get("rare", []):
        direction = r.get("direction", ">")
        p = float((x > r["threshold"]).mean() if direction == ">" else (x < r["threshold"]).mean())
        s[f"share_{'sup' if direction == '>' else 'inf'}_{r['threshold']}"] = round(p, 5)
        if p > r["max_share"] + margin(r["max_share"], len(x)):
            alerts.append(dict(factor=name, severity=r.get("severity", "blocking"),
                                text=f"{p:.2%} of values {direction} {r['threshold']} (maximum allowed share "
                                      f"{r['max_share']:.2%})"))
    return s, alerts


def check_proportions(name, f, lines):
    field = f.get("field", name)
    vals = [str(l.get(field)) for l in lines if field in l and keep_line(l, f.get("selector"))]
    s = {"n": len(vals)}
    alerts = []
    if not vals:
        return s, alerts
    from collections import Counter
    c = Counter(vals)
    props = {k: round(v / len(vals), 4) for k, v in sorted(c.items(), key=lambda t: -t[1])}
    s["proportions"] = props
    bounds = f.get("values", {})
    for k, (lo, hi) in bounds.items():
        p = props.get(k, 0.0)
        if not lo <= p <= hi:
            alerts.append(dict(factor=name, severity=f.get("severity", "blocking"),
                                text=f"\"{k}\": {p:.1%} outside the interval [{lo:.0%}, {hi:.0%}]"))
    others = sum(p for k, p in props.items() if k not in bounds)
    if bounds and others > f.get("others_max", 0.0) + 1e-9:
        alerts.append(dict(factor=name, severity=f.get("severity", "blocking"),
                            text=f"values not in the list: {others:.1%} (max {f.get('others_max', 0.0):.0%})"))
    return s, alerts


# ---------- contact sheets ----------

def page_thumbnail(shard, lines, j, X, height=300):
    from PIL import Image
    l = lines[j]
    if X is not None:
        im = Image.fromarray(X[l["i"]])
        if X.shape[1] <= 64:   # reader text lines (32 x 256): enlarged, not reduced
            height = 64
    else:
        im = Image.open(os.path.join(shard, l["image"])).convert("RGB")
        im.thumbnail((4 * height, 4 * height))
    return im.resize((max(1, int(im.width * height / im.height)), height))


def sheet(cells_, path_, title, cols=4):
    """cells_: [(PIL image, caption)]."""
    from PIL import Image, ImageDraw
    if not cells_:
        return None
    lw = max(c[0].width for c in cells_)
    lh = max(c[0].height for c in cells_) + 26
    rows = -(-len(cells_) // cols)
    out = Image.new("RGB", (cols * (lw + 8), rows * lh + 34), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((6, 8), title, fill=(0, 0, 0))
    for k, (im, leg) in enumerate(cells_):
        x, y = (k % cols) * (lw + 8), 34 + (k // cols) * lh
        out.paste(im.convert("RGB"), (x, y))
        d.text((x + 2, y + im.height + 4), leg, fill=(0, 0, 0))
    out.save(path_, quality=88)
    return path_


def factor_sheet(shard, lines, name, vals, X, directory, n=12, n_med=4):
    """Pages at the extremes of the factor (highest value of the page for a per-word factor) and medians."""
    per_page, mini = {}, {}
    for v, j in vals:
        per_page[j] = max(per_page.get(j, -np.inf), v)
        mini[j] = min(mini.get(j, np.inf), v)
    if not per_page:
        return None
    items = sorted(per_page.items(), key=lambda t: t[1])
    choice_ = items[-n:][::-1]
    # minima: smallest value of the page (per-word factors: the smallest word, the narrowest gap)
    bottom = sorted(mini.items(), key=lambda t: t[1])[:max(4, n // 2)]
    m = len(items) // 2
    med = items[max(0, m - n_med // 2):m + n_med - n_med // 2]
    cell = []
    seen = set()
    for group, lst in (("max", choice_), ("med", med), ("min", bottom)):
        for j, v in lst:
            if j in seen:
                continue
            seen.add(j)
            try:
                im = page_thumbnail(shard, lines, j, X)
            except Exception:
                continue
            l = lines[j]
            cell.append((im, f"{group} {v:.3g} | {l.get('style', '')[:4]} {l.get('defect', '')[:10]} p{l['i']}"))
    return sheet(cell, os.path.join(directory, f"{name}.jpg"), f"{os.path.basename(shard)}: {name} (max, medians, min)")


def bench_gaps(shard, n=24):
    """Gaps between letters measured on the final image of the words of a benchmark (same measurement as on real photos)."""
    from PIL import Image
    from variety.image_measures import max_gap
    truth_ = json.load(open(os.path.join(shard, "ground_truth.json")))
    res = []
    for name, v in truth_.items():
        g = np.asarray(Image.open(os.path.join(shard, name)).convert("L"))
        for o in v.get("objects", []):
            if o.get("category") != "word" or o.get("hidden") or o.get("partial") or o.get("other"):
                continue
            q = np.asarray(o["quad"], float)
            if min(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[1] - q[0])) < 24:
                continue   # word smaller than 24 px: gap measurement not meaningful (real photos: words of at least 37 px)
            b = max_gap(g, o["quad"])
            if b is not None:
                res.append((b, name, o["quad"], v.get("style"), o.get("alteration")))
    return res


def gaps_sheet(shard, res, directory, n=28):
    from PIL import Image
    from variety.image_measures import rectify
    if not res:
        return None
    res = sorted(res, key=lambda t: -t[0])
    m = len(res) // 2
    sel = [("max", r) for r in res[:n]] + [("med", r) for r in res[m - 4:m + 4]]
    cache, cell = {}, []
    for g_, (b, name, q, st, alt) in sel:
        if name not in cache:
            cache[name] = np.asarray(Image.open(os.path.join(shard, name)).convert("L"))
        c = rectify(cache[name], q)
        if c is None:
            continue
        im = Image.fromarray(c)
        im = im.resize((min(520, int(im.width * 64 / im.height)), 64))
        background = Image.new("L", (520, 64), 255)
        background.paste(im, (0, 0))
        cell.append((background, f"{g_} {b:.2f} {str(st)[:4]} {alt or ''} {name}"))
    return sheet(cell, os.path.join(directory, "max_letter_gap_image.jpg"),
                   f"{os.path.basename(shard)}: largest gaps between letters (image measurement, word height)", cols=2)


# ---------- audit ----------

def read_shard_log(shard):
    """(config, lines): variety log of a batch (NPZ file or benchmark directory)."""
    if os.path.exists(J.log_path(shard)):
        return J.read_log(shard)
    raise FileNotFoundError(f"no log for {shard}")


def run_audit(shard, registry=REGISTRY, extremes=12, sheets=True):
    reg = json.load(open(registry))
    config, lines = read_shard_log(shard)
    gen = (config or {}).get("generator") or (lines[0]["gen"] if lines else "?")
    f_json, f_md, directory = audit_paths(shard)
    os.makedirs(directory, exist_ok=True)
    X = None
    if not os.path.isdir(shard) and sheets:
        X = np.load(shard)["x"]
    res = dict(shard=os.path.abspath(shard), date=datetime.datetime.now().isoformat(timespec="seconds"),
               generator=gen, config=config, pages=len(lines), registry_version=reg.get("version"),
               factors={}, alerts=[], sheets={})
    if not os.path.isdir(shard):
        res["sha256"] = sha256(shard)
        res["size"] = os.path.getsize(shard)
    if os.path.exists(J.log_path(shard)):
        res["log_sha256"] = sha256(J.log_path(shard))
    presents = set(k for l in lines for k in l)
    covered = set()
    for name, f in reg["factors"].items():
        if gen not in f.get("generators", []):
            continue
        field = f.get("field", name)
        covered.add(field)
        if field not in presents:
            if f.get("required", True):
                res["alerts"].append(dict(factor=name, severity="blocking",
                                           text=f"factor missing from the log (field {field})"))
            continue
        if f.get("type") == "proportions":
            s, al = check_proportions(name, f, lines)
        else:
            vals = values(lines, name, f)
            s, al = check_numeric(name, f, vals)
            if sheets and vals and f.get("sheet", True):
                p = factor_sheet(shard, lines, name, vals, X, directory, n=extremes)
                if p:
                    res["sheets"][name] = p
        res["factors"][name] = dict(stats=s, real=f.get("real"), range=f.get("range"))
        res["alerts"] += al
    res["uncovered"] = sorted(presents - covered - {"i", "gen", "image"})
    if os.path.isdir(shard) and os.path.exists(os.path.join(shard, "ground_truth.json")) and \
            any(gen in f.get("generators", []) for n_, f in reg["factors"].items() if n_ == "max_letter_gap"):
        try:
            bl = bench_gaps(shard)
            f = reg["factors"].get("max_letter_gap_image", {})
            vals = [(b, 0) for b, *_ in bl]
            s, al = check_numeric("max_letter_gap_image", f, vals) if f else (stats([b for b, *_ in bl]), [])
            res["factors"]["max_letter_gap_image"] = dict(stats=s, real=f.get("real"), range=f.get("range"))
            res["alerts"] += al
            if sheets:
                p = gaps_sheet(shard, bl, directory)
                if p:
                    res["sheets"]["max_letter_gap_image"] = p
        except ImportError as e:
            res["alerts"].append(dict(factor="max_letter_gap_image", severity="info",
                                       text=f"image measurement not possible ({e}): run with opencv"))
    res["status"] = "fail" if any(a["severity"] == "blocking" for a in res["alerts"]) else "pass"
    json.dump(res, open(f_json, "w"), indent=1, ensure_ascii=False, default=str)
    open(f_md, "w").write(report(res))
    return res


def fmt(v):
    return "" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))


def report(res):
    L = [f"# Variety audit: `{os.path.basename(res['shard'])}`", "",
         f"Generator `{res['generator']}`, {res['pages']} pages, configuration signature "
         f"`{(res.get('config') or {}).get('signature')}`, registry {res.get('registry_version')}, {res['date']}.", "",
         f"**Status: {res['status']}**", ""]
    if res["alerts"]:
        L += ["## Alerts", ""] + [f"- {a['severity']} — `{a['factor']}` : {a['text']}" for a in res["alerts"]] + [""]
    L += ["## Factors", "", "| Factor | n | median | p90 | p99 | max | real (median / p99 / max) | range |",
          "|---|---|---|---|---|---|---|---|"]
    for name, d in res["factors"].items():
        s = d["stats"]
        r = d.get("real") or {}
        if "proportions" in s:
            props = ", ".join(f"{k} {v:.0%}" for k, v in list(s["proportions"].items())[:6])
            L.append(f"| {name} | {s['n']} | {props} | | | | {r.get('text', '') if isinstance(r, dict) else ''} | |")
        else:
            L.append(f"| {name} | {s.get('n')} | {fmt(s.get('q50'))} | {fmt(s.get('q90'))} | {fmt(s.get('q99'))} | "
                     f"{fmt(s.get('max'))} | {fmt(r.get('q50'))} / {fmt(r.get('q99'))} / {fmt(r.get('max'))} | "
                     f"{d.get('range')} |")
    if res.get("uncovered"):
        L += ["", "Log fields without a registry entry: " + ", ".join(f"`{k}`" for k in res["uncovered"])]
    if res["sheets"]:
        L += ["", "## Contact sheets", ""] + [f"- `{k}` : `{v}`" for k, v in res["sheets"].items()]
    return "\n".join(L) + "\n"


def validate(shard, by, note):
    f_json, _, _ = audit_paths(shard)
    res = json.load(open(f_json))
    if res["status"] != "pass":
        sys.exit(f"audit failed: {f_json}; fix the generator before validating")
    sig = (res.get("config") or {}).get("signature")
    if not sig:
        sys.exit("batch without configuration signature (log without header)")
    val = json.load(open(VALIDATIONS)) if os.path.exists(VALIDATIONS) else {}
    val[sig] = dict(generator=res["generator"], env=res["config"].get("env"), sources=res["config"].get("sources"),
                    date=datetime.date.today().isoformat(), by=by, note=note, examined_shard=res["shard"],
                    sheets=sorted(res["sheets"]))
    json.dump(val, open(VALIDATIONS, "w"), indent=1, ensure_ascii=False, sort_keys=True)
    print(f"configuration {sig} validated ({res['generator']})")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("shard")
        ap.add_argument("--by", required=True)
        ap.add_argument("--note", required=True)
        a = ap.parse_args()
        return validate(a.shard, a.by, a.note)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("shard")
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--extremes", type=int, default=12)
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    res = run_audit(a.shard, a.registry, a.extremes, not a.no_sheets)
    print(report(res))
    sys.exit(0 if res["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
