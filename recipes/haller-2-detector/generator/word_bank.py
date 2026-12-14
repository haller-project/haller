"""Word bank of real hands for the page mix (page_mix.RealHand), built from word strips.

Source: real-hand word strips (NPZ files: x 32 x 256 strips, light ink on black background, text scaled to the strip
height; fields w (text width), y (label), hand (writer), keep (strip kept)), real words from the training hands only.
Files: web-confident, csafe, scads-german, banq, wielkopolska, cremma (lots of haller.realwords: STRIPS_DIR/<lot>.npz).
At the detector input (288 x 384) a word is 6 to 20 px high, so the 32 px strip is sufficient.

Per word (kept strips only, letters only, at least 2 characters): ink = value / 255; ink box; case read from the
image (labels are lowercase); reference height (capitals: rows between 2 % and 98 % of the cumulative ink; otherwise
central band of the profile, x-height) and baseline; letter contrast rule (groups of inked columns: 95th percentile
of each group >= 70 % of the most contrasted one); word scaled to the reference height REF (capitals 40 px, otherwise
24 px); at most MAX_PER_HAND words per hand, hands with at least MIN_PER_HAND words.

Storage: BANK/mains/<id>.pkl.gz = dict(source, hand, subset, letter_case (majority case), words=[dict(alpha uint8,
base (baseline, px), letter_case, cleaned, text)]); BANK/index.json = {id: dict(source, n, letter_case)}.

    python3 word_bank.py STRIPS_DIR BANK            build the bank
    python3 word_bank.py STRIPS_DIR BANK --sheets N  visual check sheets (40 randomly drawn words per sheet)
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import pickle

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fonts import load_font, print_font

# strip lot (file name, as built by haller.realwords) -> source name; the source name enters the hand id (hash), and
# keeps the values of the original run
STRIP_FILES = {"web-confident": "web", "csafe": "csafe", "scads-german": "scads", "banq": "banq",
               "wielkopolska": "pologne", "cremma": "cremma"}
# Hand ids of the strip files of the original run, from the ids written by haller.realwords: the hash that draws the
# words of a hand (and the stored hand id) use them, so the bank and the pages are those of the original run.
HAND_ID_PREFIXES = {
    "csafe": ("csafe:", ""), "scads": ("scads-german:", "scads_de:"), "banq": ("banq:", "copiste_banq:"),
    "pologne": ("wielkopolska:ID_", "wielkopolska:v2-ID_"), "cremma": ("cremma:", "cremma_wiki:"),
    "web": ("ewcce:", "ewcce:EWCCE-DATA scripteur "),
}


# the original BAnQ strip file stored the hand ids in a fixed-width array of 36 characters (longer ids truncated)
HAND_ID_WIDTH = {"banq": 36}


def original_hand_id(source, hand):
    old, new = HAND_ID_PREFIXES.get(source, ("", ""))
    h = new + hand[len(old):] if old and hand.startswith(old) else hand
    return h[:HAND_ID_WIDTH[source]] if source in HAND_ID_WIDTH else h


CONTRAST_RULE = 0.70
MAX_PER_HAND = 40
MIN_PER_HAND = 6
REF = {"capitals": 40.0, "lowercase": 24.0, "mixed": 24.0}


def letter_case(t):
    return "capitals" if t.isupper() else ("lowercase" if t.islower() else "mixed")


def column_groups(m, min_part=0.03):
    col = m.sum(0)
    on = col > 0
    out, i, n = [], 0, len(col)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    tot = m.sum()
    return [(a, b) for a, b in out if m[:, a:b].sum() >= min_part * tot]


def clean_lines(a, m):
    """Remove rows of form dots (at least 5 small components aligned over a large part of the width) and long thin
    horizontal strokes (underline, form line); a visual check found 8 % of defective words, half of them due to a
    dotted line below the word. Returns (a, m, retire)."""
    from scipy import ndimage
    H, W = m.shape
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return a, m, False
    sl = ndimage.find_objects(lab)
    small_components = []
    removed = np.zeros(n + 1, bool)
    for i, s_ in enumerate(sl, 1):
        h, w = s_[0].stop - s_[0].start, s_[1].stop - s_[1].start
        if w >= 0.55 * W and h <= max(3, 0.14 * H):
            removed[i] = True              # long thin horizontal stroke
        elif h <= 0.22 * H and w <= 0.22 * H:
            small_components.append((i, (s_[0].start + s_[0].stop) / 2, (s_[1].start + s_[1].stop) / 2))
    if len(small_components) >= 5:
        ys = np.array([p[1] for p in small_components])
        for y0 in np.unique(np.round(ys)):
            grp = [p for p in small_components if abs(p[1] - y0) <= 0.08 * H + 1]
            xs = [p[2] for p in grp]
            if len(grp) >= 5 and max(xs) - min(xs) >= 0.4 * W:
                for p in grp:
                    removed[p[0]] = True
    if not removed.any():
        return a, m, False
    kept = ~removed[lab] | (lab == 0)
    m = m & kept
    a = np.where(kept, a, 0)
    return a, m, True


def word(band, w, c=None):
    a = band[:, :max(2, int(w))].astype(np.float32) / 255.0
    m = a > 0.25
    if m.sum() < 8:
        return None, "no ink"
    a, m, removed = clean_lines(a, m)
    if m.sum() < 8:
        return None, "no ink"
    ys, xs = np.nonzero(m)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    prof = m.sum(1).astype(float)
    if c is None:   # case read from the image (strip labels are lowercase): capitals when the central band
        on = prof >= 0.35 * prof.max()        # of the profile covers at least 75 % of the ink height
        i = int(prof.argmax())
        b0, b1 = i, i + 1
        while b0 > 0 and on[b0 - 1]:
            b0 -= 1
        while b1 < len(on) and on[b1]:
            b1 += 1
        c = "capitals" if (b1 - b0) >= 0.75 * len(prof) else "lowercase"
    if c == "capitals":
        cum = np.cumsum(prof) / prof.sum()
        b0, b1 = int(np.searchsorted(cum, 0.02)), int(np.searchsorted(cum, 0.98)) + 1
    else:
        on = prof >= 0.35 * prof.max()
        i = int(prof.argmax())
        b0, b1 = i, i + 1
        while b0 > 0 and on[b0 - 1]:
            b0 -= 1
        while b1 < len(on) and on[b1]:
            b1 += 1
    ref = b1 - b0
    if ref < 4:
        return None, "small"
    gs = column_groups(m)
    cs = [float(np.percentile(a[:, g0:g1][m[:, g0:g1]], 95)) for g0, g1 in gs if m[:, g0:g1].any()]
    if not cs or min(cs) < CONTRAST_RULE * max(cs):
        return None, "contrast"
    s = REF[c] / ref
    h, wd = a.shape
    al = np.asarray(Image.fromarray(a).resize((max(2, int(round(wd * s))), max(2, int(round(h * s)))), Image.BILINEAR))
    return dict(alpha=np.clip(al * 255, 0, 255).astype(np.uint8), base=float(b1 * s), letter_case=c,
                cleaned=bool(removed)), "ok"


def sheets(bank, n, rng_seed=5313):
    """Visual check sheets: 40 randomly drawn words (random hand, random word), 2 columns."""
    idx = json.load(open(os.path.join(bank, "index.json")))
    ids = sorted(idx)
    rng = np.random.default_rng(rng_seed)
    os.makedirs(os.path.join(bank, "sheets"), exist_ok=True)
    try:
        font = load_font(print_font("dejavu/DejaVuSans.ttf"), 14)
    except OSError:
        font = ImageFont.load_default()
    sheet_index = {}
    for p in range(n):
        im = Image.new("L", (1100, 20 * 70 + 10), 255)
        d = ImageDraw.Draw(im)
        elems = []
        for k in range(40):
            cid = ids[int(rng.integers(len(ids)))]
            h = pickle.load(gzip.open(os.path.join(bank, "mains", cid + ".pkl.gz")))
            j = int(rng.integers(len(h["words"])))
            m = h["words"][j]
            a = 255 - m["alpha"].astype(np.float32)
            s = min(1.0, 60 / a.shape[0], 420 / a.shape[1])
            w = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((max(2, int(a.shape[1] * s)),
                                                                             max(2, int(a.shape[0] * s))))
            x0, y0 = (k // 20) * 550, (k % 20) * 70 + 5
            d.text((x0 + 2, y0 + 20), f"{k + 1}", fill=0, font=font)
            im.paste(w, (x0 + 30, y0))
            d.text((x0 + 460, y0 + 20), m["text"][:12], fill=90, font=font)
            elems.append(dict(main=cid, j=j, text=m["text"], source=h["source"]))
        name = f"p{p:03d}.png"
        im.save(os.path.join(bank, "sheets", name))
        sheet_index[name] = elems
    json.dump(sheet_index, open(os.path.join(bank, "sheets", "index.json"), "w"), ensure_ascii=False, indent=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards")
    ap.add_argument("bank")
    ap.add_argument("--sheets", type=int, default=0)
    a = ap.parse_args()
    if a.sheets:
        sheets(a.bank, a.sheets)
        return
    os.makedirs(os.path.join(a.bank, "mains"), exist_ok=True)
    counts = collections.Counter()
    idx = {}
    for f, src in STRIP_FILES.items():
        d = np.load(os.path.join(a.shards, f + ".npz"))
        x, w, y = d["x"], d["w"], d["y"]
        mn = d["hand"]   # writer of each strip
        g = d["keep"]   # strip kept
        par = collections.defaultdict(list)
        for i in range(len(x)):
            t = str(y[i])
            if g[i] and len(t) >= 2 and t.isalpha() and t.isascii():
                par[original_hand_id(src, str(mn[i]))].append(i)
        for main, ids in sorted(par.items()):
            cid = hashlib.sha1(f"{src}|{main}".encode()).hexdigest()[:12]
            rng = np.random.default_rng(int(cid, 16) % 2 ** 32)
            words = []
            for i in rng.permutation(ids):
                if len(words) >= MAX_PER_HAND:
                    break
                r, reason = word(x[i], w[i])
                counts[reason] += 1
                if r is not None:
                    r.update(text=str(y[i]))
                    words.append(r)
            if len(words) < MIN_PER_HAND:
                counts["hand_rejected"] += 1
                continue
            cs = collections.Counter(m["letter_case"] for m in words).most_common(1)[0][0]
            with gzip.open(os.path.join(a.bank, "mains", cid + ".pkl.gz"), "wb") as o:
                pickle.dump(dict(source=src, hand=main, subset="train", letter_case=cs, words=words), o, protocol=4)
            idx[cid] = dict(source=src, n=len(words), letter_case=cs)
        print(src, len(par), "hands", dict(counts), flush=True)
    json.dump(idx, open(os.path.join(a.bank, "index.json"), "w"))
    par = collections.Counter(v["source"] for v in idx.values())
    print("hands kept", len(idx), dict(par), "words", sum(v["n"] for v in idx.values()),
          "boxes", dict(collections.Counter(v["letter_case"] for v in idx.values())), dict(counts))


if __name__ == "__main__":
    main()
