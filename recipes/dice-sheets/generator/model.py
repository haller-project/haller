"""Realism model of the dice-sheet generator: the base generator of sheets.py (both layout variants, NIST writers)
plus optional changes selected by a JSON configuration ({} = sheets.py unchanged). config/default.json holds the
configuration I use; generate.py resolves its file paths and calls make().

Changes draw from their own generator (seed, index, 7777): two models render twin sheets (same layout, rolls and
writer), differing only by the changes under test.

Model keys:
  scene (bool)        the whole page in a scene instead of the cut-out written area on a flat colour: the camera
                      frames the written area (sheets.frame_content window, zoomed out x zoom), so page edges and
                      the table appear only where a real framing shows them; table textures (wood, plain desk,
                      cloth), drop shadow of the page, gentle page bend with its shading, vignetting, white balance,
                      occasional soft shadow of the phone or hand.
  zoom [a, b]         zoom-out range of the camera window (default [1.0, 1.35])
  bend (float)        page bend amplitude in pixels of the frame (default 6)
  pressure (float)    pen pressure varying along the strokes: the ink of every glyph and hand-drawn line is
                      multiplied by 1 - pressure * u, u a smooth random field (scale about a third of the glyph)
                      in [0, 1]
  context (float)     probability of other handwritten content on the page outside the dice block (title lines,
                      notes, a tally table, a date), in the writer's hand
  show_through (float) probability of the writing of the back of the page showing through (mirrored, blurred)
  creases (float)     probability of one or two fold creases across the page
  spiral (float)      probability of a spiral-bound notebook page (holes along one edge)
  tight_gap [lo, hi]  gap range of the plain_tight rows (share of the digit height; generator: -0.22 to 0.04)
  nist_share (float)  share of the font writers replaced by NIST SD19 writers (real hands)
  page_scale [a, b]   the page is larger than A4 by a factor drawn in [a, b] per axis (not for the card layout):
                      the dice block covers less of it, so the camera frame lies inside the page more often and
                      the context written around the block is cut by the frame edges, as in real captures
  exposure [a, b]     exposure target of the paper (90th percentile) for normal photos (default [200, 245])
  exposure_hard [a, b] the same for hard photos (default [130, 200])
  context_table (float) probability, per free band of the context, of a hand-drawn frequency table (faces 1-6,
                      tally strokes, counts) instead of lines of notes
  plain_context (bool) context limited to what a dice-sheet writer plausibly adds: a heading (dice, rolls, D6,
                      seed), a date, a count or total, "ok" or "checked"; no word salad, no tally lines
  font_blocklist (str) file of font file names left out of the font writers (decorative, stencil, 3D or
                      printed-looking digits); a font writer drawn on a blocked font is replaced by a NIST writer
  min_stroke (float)   minimum stroke width of every glyph as a share of its height (a real pen draws at least
                      about 0.3 mm on a 4-6 mm digit); hairline fonts and thinned strokes are widened until they reach it
  words_list (float)  probability, per free band, of the numbered BIP39 words of the seed written in 2 or 3
                      columns (what a dice-seed writer copies next to the rolls)
  context_fill (bool) note lines fill the whole free band (dense pages, as in real captures)
  light_scale (float) amplitude factor of the light gradient, soft shadow, vignetting and bend shading (default 1)
  max_notes (int)     at most this many distinct plain notes per page (plain_context)
  hard_zoom_min, hard_zoom_extra (float) zoom-out range of the hard photos: [max(zoom lo, hard_zoom_min),
                      zoom hi + hard_zoom_extra] (defaults 1.15, 0.25)
  back_other (bool)   the show-through comes from writing on the back of the sheet (rolls, words, notes in the same
                      hand), not from the mirrored front page
  shadow_edge [a, b]  width range of the edge of the phone or hand shadow, share of the frame (default [0.02, 0.08])
  context_lines (int)  maximum number of note lines per free band (default 8)
  context_side (float) probability of notes in the free band at the right of the dice block
  thin_pens (float)   share of the bold pens (stroke 2) drawn as medium pens (stroke 1) and of the very bold pens
                      (stroke 3) drawn as bold (stroke 2)
  legacy_defects (bool) restores the generator as it was before 2026-12-21: count notes drawn in
                      {50, 99, 100}, frequency tables drawn in 3-21 per face, thinned strokes on every font
  roll_h [a, b]       generator v5: the camera window is rescaled so that the median roll is log-uniform in [a, b]
                      detector pixels high (detector input = 0.3 x the 960 x 1280 frame); b is lowered to the tallest median
                      roll that keeps every roll in the frame (the truth photo keeps roll_h_target, roll_h_det, roll_h_clamped);
                      pages only. Slips: scene_bg key fill_log
  frame_shift (float) generator v5: share of the pages whose camera window is shifted about the block of rolls, so the
                      sheet runs out of the frame on one or two sides while every roll stays in it (truth: shifted)
  commas (float)      generator v5: share of the non-tight plain sheets whose rolls are separated by hand-drawn commas
  dotgrid (float)     generator v5: share of the squared and plain (unlined) sheets on dot-grid paper (rows on the dots)
  slip_order (float)  generator v5: share of the two-column slips written down the columns (left column, then right);
                      the truth field `order` is "columns" or "rows" (left group, right group, next row)
  show_through_scale (float) factor on the strength of the show-through of the back (default 1)
  camera.rot_max (float) cap in degrees of the in-plane rotation of the camera (v5: rot_sd 6, rot_max 20)
  slip (float)        probability of the slip scene instead of a page (slip.py): a small torn or cut slip with
                      large rolls in 5-digit groups, held by thumbs or lying on wood, a placemat or a desk next to a
                      device, a pen or a cable, captured like a video frame (no page context)
  slip_zoom [a, b]    zoom-out range of the slip scene (default [1.1, 1.7])
  slip_ink [a, b]     ink darkness range of the slip writer, who writes in grey pencil, black or blue ballpoint
  slip_words (float)  probability of the numbered word list below the rolls of a slip (default 0.4)
  slip_props (float)  probability of the props (thumbs, device, pen) on a slip (default 1)
  extras (dict)       marks and text of real sheets around the rolls: separators, letter prefixes, row labels, text beside the block, bars (extras.py)
  legacy_rolls (bool) rolls and counts as before 2026-12-22 (needed to reproduce earlier data): half of the sheets written with a
                      loaded die (30 % rich in 1, 20 % rich in 5 and 6), plain rows that run past the edge of the paper losing their last rolls,
                      and the ")" of the row and word numbers missing for the NIST and EMNIST writers.
                      Without it: a fair die unless roll_mix or rare_value is given (truth field dice), every roll written
  incomplete (float)  share of the sheets on which the last 1 to 4 rolls are not written (truth field incomplete; n keeps the stated count)
  ink [a, b]          every writer writes in pencil, ink darkness in [a, b] (slips: slip_ink)
  irregular (dict)    {"pitch": sd, "size": sd}: uneven spacing and digit height on spaced plain rows (slips: hand.pitch_sd, hand.size_sd), sd of the logarithm
  uneven (dict)       generator v6.1, every sheet: {"pitch": LAW, "size": LAW}, sd of the logarithm of the interval between two digits (slips) and of the height of
                      every digit (all layouts), one value of each per sheet (truth field uneven). LAW: {"median", "sigma", "lo", "hi"} lognormal, clipped,
                      or {"uniform": [a, b], "zero": share of the sheets at 0}
  slip_colgap [a, b]  gap between the two columns of a slip, in roll heights (default 1.0 to 2.2)
  camera.rot (float)  in-plane rotation of the camera in degrees, instead of the draw; slips on a background: scene_bg.tilt
  modes (dict)        generator v6: marks, text and capture seen on real sheets, each drawn per sheet with its own probability (modes.py)
  rare_value (list)   [lo, hi]: one digit value, drawn at random, is written lo to hi times on the sheet only; the other rolls are fair among the five others
  slip_marks (dict)   overrides of the paper marks keys for slips (e.g. {"show_through": 0, "creases": 0})
  slip_nist (bool)    slips written by NIST SD19 writers (real hands) only
  slip_two_col (float) share of the slips written in two columns of groups (default 0.25); the others have one column, in rows of ten above 60 rolls
  legacy_slips (bool) slips as generated before 2026-12-22: roll digits drawn only among the writers with NIST letters
                      (9 of the 319 held-out writers), two columns on 65 % of the 50-roll and all the 99-roll
                      slips without row labels; needed to reproduce earlier data
  slip_wood (float)   probability of a wood table instead of a plain desk or cloth behind a slip
  slip_exposure [a, b] exposure target of the slip paper (hard photos: 30 and 20 lower)
  stroke_rel (float)  a pen widening (dilation of 3, 5 or 7 pixels) is reduced while its widening exceeds this
                      share of the glyph height: no blob digits at small sizes
  letter_font (bool)  writers without letter glyphs of their own (NIST, EMNIST) write letters with one
                      handwriting font of the font list (not blocked), drawn per writer, instead of EMNIST letters
  note_scale [a, b]   height range of the context notes, share of the roll height (default [0.7, 1.05])
  pen_norm [a, b]     NIST writers draw every digit with one pen: each glyph is reduced to its skeleton and redrawn
                      with a disc of width drawn once per writer in [a, b] x glyph height (NIST scans of different
                      sizes otherwise give a stroke width that changes from digit to digit). Ink thicker than the writer's own
                      stroke (the filled loop of a 6, a closed corner) is kept
  legacy_pen (bool)   pen_norm as before 2026-12-24 (needed to reproduce earlier data): the skeleton alone is redrawn, so a loop
                      filled with ink becomes a plain stroke
  slip_bold (float)   probability that a slip writer keeps a bold pen or marker (stroke up to 3) instead of the
                      ballpoint or pencil width (stroke at most 1)
  slip_pitch [a, b]   centre-to-centre pitch of the digits of a group on a slip, in roll heights (the references
                      show 1.26-1.39 per image; without the key the digits sit 0.08-0.3 heights apart, pitch about 0.9)
  camera (dict)       pinhole camera instead of the corner jitter (camera_quad): near-frontal tilt (half-normal,
                      "tilt_sd" 7 degrees, "tilt_sd_hard" 10, at most "tilt_max" 25), in-plane rotation ("rot_sd" 2,
                      "rot_sd_hard" 3), field of view "fov" [55, 70], the window kept at 3:4 (no stretch)
  capture (dict)      low-resolution phone or video capture instead of the plain sensor stage, with probability "p"
                      (slips only unless "pages" is true): the frame is reduced by a factor drawn in "down" (default
                      [1.6, 2.6]), gets sensor noise there ("noise", default [1.5, 4]), is denoised (bilateral
                      filter, "denoise" sigma range, default [8, 20]), sharpened ("sharpen", unsharp amount, default
                      [0, 0.6]; "min_roll": the reduction leaves at least this height in pixels to the median roll), JPEG-compressed at low resolution ("quality", default [55, 85]), then upscaled back
                      to 960 x 1280 and saved at JPEG quality 92. Own draws: the scene is the twin of the model
                      without the key.
  hand (dict)         handwriting layout of the slip writer (slips only): per-digit rotation sd "rot_sd" degrees
                      (generator 3.5), slant jitter sd "slant_sd" around the writer's slant (generator 0.05), per-digit
                      size jitter sd "size_sd" (generator about 0.058); digits sit on a baseline (bottom aligned)
                      that drifts smoothly along a row ("wave" [a, b] amplitude in roll heights, period 5-12 heights);
                      size and pitch change smoothly along a row ("size_wave", "pitch_wave" amplitudes) with small
                      per-digit noise ("pitch_sd"; "base_sd" for the baseline, in roll heights); "ruled" replaces the
                      probability of faint ruled lines on a slip (generator 0.15)
  slip_template (dict) less regular slip layout: "groups" [[size, p], ...] group size drawn per slip (size 8 or
                      more: plain rows in one column), "dots" probability of a dot after each group (generator 0.3),
                      "plain_words" probability of a word list without numbers
  nist_screen (str)   file of NIST sample indices (.npy, or .npz with key "indices") kept by a screening with a digit
                      classifier (digits 1-6 read with high confidence; 6 with a closed loop): NIST writers draw
                      their digits 1-6 only from them
  nist_letters (str)  directory of the NIST SD19 letters (prepare_nist.py): a NIST writer writes letters (word
                      lists, notes) with its own NIST letter samples, in the same hand as its digits, instead of
                      letters of random EMNIST writers; i and j only with their dot; the word list of a slip is in the
                      hand of a writer with at least 24 distinct lowercase letters, which may not be the writer of
                      its rolls (key legacy_slips: both the same); a missing letter falls back to the same
                      writer's capital (c o s u v w x z) or to the letter of another writer; the pen_norm redraw
                      applies to these letters too
  scene_bg (dict)     slips written onto generated photographs of a blank slip (scene_bg.py) with probability "p"
                      (default 1), backgrounds from "dir" (index.json, masks, ok.txt); "fit" [a, b] share of the slip
                      plane taken by the writing, "fill" [a, b] share of the frame taken by the writing, "ink_blur",
                      "min_visible" (share of a roll box on visible paper; rolls under a thumb or an object are
                      listed in truth["photo"]["hidden"]; since 2026-12-20 a slip is redrawn (up to 60 placements) until no
                      roll is hidden, unless "allow_hidden": true reproduces the earlier behaviour), "flip" (mirror half of the backgrounds); "max_up": the frame
                      window is at least 960 / max_up background pixels wide (upscale at most max_up); the model key
                      "capture" applies to these scenes too; "ink_field" [a, b]: the ink darkness of the written
                      layer is scaled by 1 - amp x u, u a smooth field over the slip (cell about a quarter of the
                      writing), amp drawn in [a, b] (pen pressure and ink flow changing across the slip); "light"
                      [a, b]: uneven light over the frame (linear gradient and one soft shadow blob multiplying paper
                      and ink alike), amplitude drawn in [a, b]
  pages_v4 (bool)     page variety of generator v4: printed grid layout with large cells and large digits, digits
                      written low in hand-drawn grid cells, tall single-stroke 1s for some writers
  layout (str)        every still gets this layout: "slip" or a page layout of sheets.LAYOUTS_V4 ("printed_grid"
                      needs pages_v4); the layout draw is still made, so the roll count and the rolls of sheet i do
                      not change; placement, framing and photo effects follow the fixed layout and differ from the
                      unstratified sheet (stratified test sets: one seed per layout)
  layout_p [7 shares] shares of the layouts of the pages, in the order of sheets.LAYOUTS_V4 (card, hand_grid, squared, plain_spaced,
                      plain_tight, columns, printed_grid), only with pages_v4; without the key PROBS_V4
  roll_mix [3 shares] shares of the sheets with even rolls, rich in 1 (35 %) and rich in 5 and 6; without the key every die is fair (0.5, 0.3, 0.2 with legacy_rolls)
  font_stroke_min     thinnest stroke of the font writers (0: never thinned; at the sizes of the stills every thinned font breaks into dots)
  emnist_stroke_min   the same for the EMNIST writers, whose thinned digits turn into dots and blocks at small sizes
  nist_only (bool)    every writer is a NIST SD19 writer of the writer list (fonts and EMNIST digits replaced; ignored
                      without the NIST data): with writers_heldout.txt, every hand of the set is one the classifiers
                      never saw
"""
import io
import os
import re
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sheets   # noqa: E402
import slip as slipmod   # noqa: E402


def resources(fonts_dir, emnist_npz, wordlist, nist_dir, writers="writers_train.txt"):
    """Fonts, EMNIST, BIP39 words and NIST writers (writers_heldout.txt: writers kept out of training)."""
    import glob
    fonts = sorted(glob.glob(os.path.join(fonts_dir, "**", "*.[to]tf"), recursive=True), key=os.path.basename)
    e = np.load(emnist_npz)
    words = open(wordlist).read().split()
    res = dict(fonts=fonts, emnist=(e["x"], e["y"]), words=words, v2=True, v3=True)
    res["nist"] = sheets.load_nist(nist_dir, os.path.join(nist_dir, writers))
    return res


_SCREENED = {}


def screened(nist, path):
    """The NIST resources with the digits 1-6 restricted to the sample indices listed in `path`;
    other digits unchanged. A writer left without a kept sample of a digit falls back to the kept samples of all
    writers (sheets.nist_glyph)."""
    key = (id(nist), path)
    if key not in _SCREENED:
        kept = np.load(path)
        if hasattr(kept, "files"):
            kept = kept["indices"]
        screened_w = set(int(v) for v in np.unique(nist_writer_of(nist, kept)))
        # membership by a lookup table (same selection as np.isin(idx, kept), without sorting per call)
        top = max([int(kept.max(initial=-1))] + [int(v.max(initial=-1)) for v in nist["by_writer"].values()]
                  + [int(v.max(initial=-1)) for v in nist["by_char"].values()]) + 1
        is_kept = np.zeros(top, bool)
        is_kept[kept] = True
        by_writer = {}
        for (wr, c), idx in nist["by_writer"].items():
            # writers outside the screening (held-out writers) keep their own unscreened samples
            by_writer[(wr, c)] = idx[is_kept[idx]] if c in "123456" and wr in screened_w else idx
        by_char = {}
        for c, idx in nist["by_char"].items():
            f = idx[is_kept[idx]] if c in "123456" else idx
            by_char[c] = f if len(f) else idx
        _SCREENED[key] = dict(nist, by_writer=by_writer, by_char=by_char)
    return _SCREENED[key]


def nist_writer_of(nist, indices):
    """Writer numbers of NIST sample indices (from the by_writer index of the loaded writers)."""
    w = {}
    for (wr, _), idx in nist["by_writer"].items():
        for k in idx:
            w[int(k)] = wr
    return np.array([w[int(k)] for k in indices if int(k) in w], dtype=np.int64)


_LETTERS = {}


def nist_letters(nist, path):
    """NIST resources with the letters of prepare_nist.py (key "letters": glyphs, widths, heights, by_writer
    {(writer, char): indices}, by_char) for the writers of `nist`, and "letter_writers": writers with at least 24
    distinct lowercase letters. i and j samples without a separate dot above the stem are left out."""
    import cv2
    key = (id(nist), path)
    if key not in _LETTERS:
        g = np.load(os.path.join(path, "glyphs.npy"), mmap_mode="r")
        mt = np.load(os.path.join(path, "meta.npz"))
        # members read once: indexing the NpzFile re-reads and decompresses the member on every access
        chars, wn, heights, widths = mt["chars"], mt["writer_num"], mt["heights"], mt["widths"]
        allowed = set(int(v) for v in nist["writers"])
        keep = np.flatnonzero(np.isin(wn, sorted(allowed)))
        by_writer, by_char = {}, {}
        for k in keep:
            c = str(chars[k])
            if c in "ij":
                a = (np.asarray(g[k, :heights[k], :widths[k]]) > 80).astype(np.uint8)
                n, lab, st, cen = cv2.connectedComponentsWithStats(a, connectivity=8)
                if n < 3:
                    continue
                order = np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1
                stem, dot = order[0], order[1]
                if not (cen[dot][1] < st[stem, cv2.CC_STAT_TOP] + 0.25 * st[stem, cv2.CC_STAT_HEIGHT]
                        and st[dot, cv2.CC_STAT_AREA] >= 4):
                    continue
            by_writer.setdefault((int(wn[k]), c), []).append(k)
            by_char.setdefault(c, []).append(k)
        by_writer = {k: np.array(v) for k, v in by_writer.items()}
        by_char = {k: np.array(v) for k, v in by_char.items()}
        lw = sorted(w for w in allowed if sum((w, c) in by_writer for c in "abcdefghijklmnopqrstuvwxyz") >= 24)
        L = dict(glyphs=g, widths=widths, heights=heights, by_writer=by_writer, by_char=by_char)
        _LETTERS[key] = dict(nist, letters=L, letter_writers=np.array(lw))
    return _LETTERS[key]


def letter_mask(L, writer, ch, rng):
    """Ink mask of letter `ch` in the hand of NIST writer `writer` (fallbacks: the same writer's capital for letters
    of the same shape, then any writer)."""
    idx = L["by_writer"].get((writer, ch))
    if idx is None and ch in "cosuvwxz":
        idx = L["by_writer"].get((writer, ch.upper()))
    if idx is None:
        idx = L["by_char"].get(ch)
    if idx is None or len(idx) == 0:
        return None
    return sheets.nist_mask(L, int(idx[int(rng.integers(len(idx)))]))


def make(seed, i, res, m):
    """One synthetic still: JPEG bytes (960 x 1280) and the truth. The card layout uses our own card design
    (card.py), never the third-party card image."""
    if m.get("nist_screen") and res.get("nist") is not None:
        res = dict(res, nist=screened(res["nist"], m["nist_screen"]))
    if m.get("nist_letters") and res.get("nist") is not None:
        res = dict(res, nist=nist_letters(res["nist"], m["nist_letters"]))
    if m.get("pages_v4"):   # generator v4 page variety (printed grids, large digits, tall single-stroke 1s)
        res = dict(res, v4=True)
    full = {}
    orig = sheets.frame_content

    def capture(img, out, rng):
        if not is_slip and m.get("context") and mrng.random() < m["context"]:
            img = add_context(img, out, mrng, writers[-1], res, m)
        ex = m.get("extras") if picked is None else modes.marks(picked, out, np.random.default_rng([seed, i, 7805]))
        if ex:
            import extras
            img = extras.draw(img, out, np.random.default_rng([seed, i, 7801]), writers[-1], res["words"], ex)
        full["page"] = img
        if m.get("back_other") and m.get("show_through"):
            full["back"] = back_page(img.size, mrng, writers[-1], res, None if m.get("legacy_defects") else len(out["rolls"]))
        return orig(img, out, rng)

    sheets.frame_content = capture
    mrng = np.random.default_rng([seed, i, 7777])
    is_slip = bool(m.get("slip")) and mrng.random() < m["slip"]
    if m.get("layout"):   # stratified sets: the layout is fixed, the draws made before it are kept
        is_slip = m["layout"] == "slip"
        sheets.GEN["layout"] = None if is_slip else m["layout"]
    picked = None
    if m.get("modes"):
        import modes
        m, picked = modes.pick(m, np.random.default_rng([seed, i, 7803]), is_slip)
    uneven = None
    if m.get("uneven"):
        g = np.random.default_rng([seed, i, 7810])
        uneven = {k: draw_law(m["uneven"][k], g) for k in ("pitch", "size")}
        if is_slip:
            m = dict(m, irregular=dict(pitch=uneven["pitch"], size=0.0))
    patched = {}
    if is_slip:
        for k in ("layout_card", "layout_hand_grid", "layout_squared", "layout_columns", "layout_plain",
                  "layout_printed_grid"):
            patched[k] = getattr(sheets, k)

            def lay(*args, **kw):
                out = next(x for x in args if isinstance(x, dict) and "rolls" in x)
                return slipmod.layout_slip(args[0], mrng, args[1], args[2], out, res["words"], m)
            setattr(sheets, k, lay)
    if m.get("stroke_rel"):
        for k, v in patch_stroke_rel(m["stroke_rel"]).items():
            patched.setdefault(k, v)
    if m.get("pressure") or m.get("thin_pens"):
        for k, v in patch_pen(mrng, m).items():
            patched.setdefault(k, v)
    if m.get("min_stroke"):
        for k, v in patch_min_stroke(m["min_stroke"]).items():
            patched.setdefault(k, v)   # keep the original function when the pen patch wrapped it first
    import card
    if not is_slip:
        sheets.layout_card = card.layout_card   # own card design (no third-party card image)
    writers = []
    blocklist = set(open(m["font_blocklist"]).read().splitlines()) if m.get("font_blocklist") else set()
    orig_writer = sheets.Writer

    class Writer(orig_writer):
        def __init__(self, rng, fonts, emnist, nist=None):
            super().__init__(rng, fonts, emnist, nist)
            blocked = self.kind == "font" and os.path.basename(self.font or "") in blocklist
            if self.kind == "font" and nist is not None and (blocked or mrng.random() < m.get("nist_share", 0.0)):
                self.kind, self.font = "nist", None
                self.nist_writer = int(nist["writers"][int(mrng.integers(len(nist["writers"])))])
            if m.get("nist_only") and nist is not None and self.kind != "nist":
                self.kind, self.font = "nist", None
                self.nist_writer = int(nist["writers"][int(mrng.integers(len(nist["writers"])))])
            if self.kind == "font" and not m.get("legacy_defects"):   # no draw: the random stream is unchanged
                self.stroke = max(self.stroke, DOT_FONTS.get(os.path.basename(self.font or ""), self.stroke))
            if self.kind == "font" and "font_stroke_min" in m:
                self.stroke = max(self.stroke, m["font_stroke_min"])
            if self.kind == "emnist" and "emnist_stroke_min" in m:
                self.stroke = max(self.stroke, m["emnist_stroke_min"])
            if m.get("ink"):
                self.darkness, self.color = float(np.random.default_rng([seed, i, 7807]).uniform(*m["ink"])), [0.35, 0.35, 0.38]
            self.letter_font = None
            if m.get("letter_font") and self.kind != "font":
                ok = [f for f in fonts if os.path.basename(f) not in blocklist]
                self.letter_font = ok[int(mrng.integers(len(ok)))] if ok else None
            writers.append(self)

        def ink(self, ch, height, rng):
            if uneven and ch.isdigit():   # digits of uneven height, own draws
                if not hasattr(self, "hrng"):
                    self.hrng = np.random.default_rng([seed, i, 7811])
                height = height * float(np.clip(np.exp(self.hrng.normal(0, uneven["size"])), 0.55, 1.8))
            nl = self.kind == "nist" and ch.isalpha() and "letters" in (self.nist or {})
            if not (m.get("pen_norm") and self.kind == "nist" and (ch.isdigit() or nl)):
                return self._ink(ch, height, rng)
            if not hasattr(self, "pen_rel"):   # one pen per writer, own draws (twins kept)
                self.pen_rel = float(np.random.default_rng([self.nist_writer, seed, i, 7783]).uniform(*m["pen_norm"]))
            stroke, self.stroke = self.stroke, 0   # thin source at twice the size: small loops stay open
            try:
                g = self._ink(ch, 2 * height, rng)
            finally:
                self.stroke = stroke
            if g is None:
                return None
            g = pen_redraw(g, self.pen_rel * g.shape[0], ink=not m.get("legacy_pen"))
            return np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(
                (max(2, g.shape[1] // 2), max(2, g.shape[0] // 2)), Image.LANCZOS), np.float32) / 255

        def _ink(self, ch, height, rng):
            hd = m.get("hand") if is_slip else None
            if hd and ch.isdigit():   # calmer per-digit jitter: one slant per writer, little rotation and size noise
                orig_style, base = sheets.style, height * self.size
                k_rot, k_sl = hd.get("rot_sd", 1.0) / 3.5, hd.get("slant_sd", 0.015) / 0.05
                k_sz = hd.get("size_sd", 0.02) / 0.0577

                def style(g, h, slant, angle, stroke):
                    return orig_style(g, base + (h - base) * k_sz, self.slant + (slant - self.slant) * k_sl,
                                      angle * k_rot, stroke)

                sheets.style = style
                try:
                    return self._ink2(ch, height, rng)
                finally:
                    sheets.style = orig_style
            return self._ink2(ch, height, rng)

        def _ink2(self, ch, height, rng):
            if self.kind == "nist" and ch.isalpha() and "letters" in (self.nist or {}):
                g = letter_mask(self.nist["letters"], getattr(self, "letter_writer", self.nist_writer), ch, rng)
                if g is None:
                    return None
                h = height * self.size * rng.uniform(0.9, 1.1)
                if ch in "acegmnorsuvwxz":   # x-height letters (as sheets.Writer.ink)
                    h *= 0.7
                return sheets.style(g, h, self.slant + rng.normal(0, 0.05), rng.normal(0, 3.5), self.stroke)
            if self.letter_font and not ch.isdigit() and ch != " ":
                kind, font = self.kind, self.font
                self.kind, self.font = "font", self.letter_font
                try:
                    return super().ink(ch, height, rng)
                finally:
                    self.kind, self.font = kind, font
            return super().ink(ch, height, rng)

    sheets.Writer = Writer
    sheets.GEN["tight_gap"] = m.get("tight_gap")
    sheets.GEN["commas"] = float(m.get("commas", 0.0))
    sheets.GEN["true_count"] = not m.get("legacy_defects")
    sheets.GEN["dotgrid"] = float(m.get("dotgrid", 0.0))
    sheets.GEN["legacy_rolls"], sheets.GEN["incomplete"], sheets.GEN["irregular"] = bool(m.get("legacy_rolls")), float(m.get("incomplete", 0.0)), m.get("irregular")
    sheets.GEN["layout_p"], sheets.GEN["kind_p"], sheets.GEN["rare"] = m.get("layout_p"), m.get("roll_mix"), m.get("rare_value")
    orig_paper, orig_card = sheets.paper, sheets.layout_card
    if m.get("page_scale"):
        is_card = {"v": False}

        def layout_card(*args, **kw):
            is_card["v"] = True
            return orig_card(*args, **kw)

        def paper(rng, size=sheets.PAPER):
            if not is_card["v"] and tuple(size) == tuple(sheets.PAPER):
                lo, hi = m["page_scale"]
                size = (int(size[0] * mrng.uniform(lo, hi)), int(size[1] * mrng.uniform(lo, hi)))
            return orig_paper(rng, size)

        sheets.paper, sheets.layout_card = paper, layout_card
    try:
        img, truth, rng = sheets.sheet(seed, i, "train", res)
    finally:
        sheets.frame_content = orig
        sheets.Writer = orig_writer
        sheets.GEN["tight_gap"] = None
        sheets.GEN["commas"] = sheets.GEN["dotgrid"] = sheets.GEN["incomplete"] = 0.0
        sheets.GEN["legacy_rolls"], sheets.GEN["irregular"], sheets.GEN["row_cap"] = False, None, None
        sheets.GEN["true_count"] = False
        sheets.GEN["layout_p"] = sheets.GEN["kind_p"] = sheets.GEN["rare"] = None
        sheets.GEN["layout"] = None
        sheets.paper, sheets.layout_card = orig_paper, orig_card
        for k, v in patched.items():
            setattr(sheets, k, v)
    if picked is not None:
        truth["modes"] = picked
    if uneven:
        truth["uneven"] = uneven
    hard = rng.random() < 0.3
    if not m.get("scene"):
        photo, data, hm, st = sheets.photograph(img, rng, hard=hard)
        truth["photo"] = dict(st, rolls=[sheets.map_box(hm, r["box"]) for r in truth["rolls"]])
        return data, truth
    c = truth["crop"]
    page_boxes = [[b[0] + c[0], b[1] + c[1], b[2] + c[0], b[3] + c[1]] for b in (r["box"] for r in truth["rolls"])]
    pmask = None
    if is_slip:
        pw, ph = full["page"].size
        allb = page_boxes + [[b[0] + c[0], b[1] + c[1], b[2] + c[0], b[3] + c[1]] for b in truth["labels"] + truth["text"]] \
            + list(truth.get("context", []))   # word list: page coordinates
        margin = min(min(b[0] for b in allb), min(b[1] for b in allb), pw - max(b[2] for b in allb),
                     ph - max(b[3] for b in allb))
        pmask = slipmod.slip_mask(ph, pw, mrng, max(0.0, 0.7 * margin))
    sb = m.get("scene_bg")
    if is_slip and sb and np.random.default_rng([seed, i, 7781]).random() < sb.get("p", 1.0):
        import scene_bg
        cbox = [min(b[0] for b in allb), min(b[1] for b in allb), max(b[2] for b in allb), max(b[3] for b in allb)]
        for _try in range(1 if sb.get("allow_hidden") else 60):   # no image with a hidden roll: redraw the placement
            data, boxes, hidden, st = scene_bg.compose(full["page"], cbox, page_boxes, rng, mrng,
                                                       dict(sb, capture=m.get("capture")), hard)
            if not hidden:
                break
        else:
            data, boxes, hidden, st = scene_bg.compose(full["page"], cbox, page_boxes, rng, mrng,
                                                       dict(sb, capture=m.get("capture")), hard)
        if hidden and not sb.get("allow_hidden"):
            raise RuntimeError("no placement without a hidden roll after 60 draws")
        truth["photo"] = dict(st, rolls=boxes, hidden=hidden)
        return data, truth
    for k in range(20):   # no roll over the edge of the frame: the capture is drawn again, at the end without the keys that move the frame
        mk = m if k < 10 else {x: v for x, v in m.items() if x not in ("roll_h", "frame_shift")}
        data, boxes, st = scene_photo(full["page"], c, rng, mrng, mk, hard, page_boxes, full.get("back"), pmask, is_slip)
        W, H = sheets.FRAME
        if m.get("legacy_rolls") or min(min(b[0], b[1], W - b[2], H - b[3]) for b in boxes) >= -1:
            break
    else:
        raise RuntimeError(f"sheet {seed} {i}: no frame that holds every roll after 20 draws")
    truth["photo"] = dict(st, rolls=boxes)
    return data, truth


def draw_law(c, g):
    """One value of a law of the key `uneven`; two draws whatever the law."""
    u, z = g.random(), g.normal()
    if "uniform" in c:
        zero = c.get("zero", 0.0)
        return 0.0 if u < zero else float(c["uniform"][0] + (u - zero) / (1 - zero) * (c["uniform"][1] - c["uniform"][0]))
    return float(np.clip(c["median"] * np.exp(c["sigma"] * z), c["lo"], c["hi"]))


def pen_redraw(g, width, ink=False):
    """The glyph redrawn with a pen of constant width (pixels): morphological skeleton of the ink mask, dilated by a
    disc. Every digit of a writer then has the same stroke width, whatever the size of its NIST scan.

    ink: the ink that remains when the mask is eroded by half the difference between its median stroke and the pen is
    kept too. An even stroke gives the pen line and adds nothing; what is thicker than the median stroke stays thicker.
    A mask thinner than the pen is redrawn from its skeleton alone."""
    import cv2
    r = max(1, int(round(width / 2)))
    m = np.pad((g > 0.45).astype(np.uint8), r + 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    skel = thin(m)
    out = cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if ink and skel.any():
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        half = float(np.median(d[skel > 0]))   # half of the median stroke
        if half > r:
            out = np.maximum(out, (d > half - r).astype(np.uint8))
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.5 + 0.1 * r)
    ys, xs = np.nonzero(out > 0.1)
    return np.clip(out[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 1.2, 0, 1) if len(ys) else g


def thin(m):
    """Zhang-Suen thinning of a 0/1 mask (one-pixel skeleton without spurs from the stroke width): compiled
    implementation of thinning.py, bit-identical to thin_reference."""
    import thinning
    return thinning.thin(m)


def thin_reference(m):
    """Zhang-Suen thinning in numpy, the reference of thinning.py (identity tests)."""
    img = m.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            P2, P3, P4, P5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            P6, P7, P8, P9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(x.astype(np.int32) for x in nb)
            A = sum(((nb[j] == 0) & (nb[(j + 1) % 8] == 1)).astype(np.int32) for j in range(8))
            if step == 0:
                c = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            rm = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any():
                img[rm] = 0
                changed = True
        if not changed:
            return img


def patch_pen(mrng, m):
    """Pen changes of the model, applied by wrapping sheets.style and sheets.put (restored by make)."""
    import cv2
    orig = dict(style=sheets.style, put=sheets.put)
    q, amp = m.get("thin_pens", 0.0), m.get("pressure", 0.0)

    def style(mask, height, slant, angle, stroke):
        if stroke >= 2 and mrng.random() < q:
            stroke -= 1
        return orig["style"](mask, height, slant, angle, stroke)

    def put(canvas, ink, x, y, darkness, color):
        if amp > 0 and ink.ndim == 2 and min(ink.shape) >= 4:
            h, w = ink.shape
            cell = max(3.0, max(h, w) / 3)
            g = mrng.uniform(0, 1, (int(h / cell) + 2, int(w / cell) + 2)).astype(np.float32)
            u = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            ink = ink * (1 - amp * u)
        return orig["put"](canvas, ink, x, y, darkness, color)

    sheets.style, sheets.put = style, put
    return orig


def patch_stroke_rel(q):
    """Reduces the pen widening of small glyphs (wraps sheets.style; restored by make): stroke k dilates by
    2k pixels; it is lowered while 2k > q x height."""
    orig = sheets.style

    def style(mask, height, slant, angle, stroke):
        while stroke > 0 and 2 * stroke > q * height:
            stroke -= 1
        return orig(mask, height, slant, angle, stroke)

    sheets.style = style
    return dict(style=orig)


def stroke_width(a):
    """Mean stroke width in pixels of a glyph mask (0-1): twice the ink area over the contour length."""
    b = a > 0.5
    if b.sum() == 0:
        return 0.0
    edge = b & ~(np.roll(b, 1, 0) & np.roll(b, -1, 0) & np.roll(b, 1, 1) & np.roll(b, -1, 1))
    return 2.0 * b.sum() / max(1, edge.sum())


def patch_min_stroke(q):
    """Widens every glyph whose stroke is thinner than q x its height (wraps sheets.style; restored by make)."""
    orig = sheets.style

    def style(mask, height, slant, angle, stroke):
        a = orig(mask, height, slant, angle, stroke)
        target = q * a.shape[0]
        for _ in range(4):
            if stroke_width(a) >= target:
                break
            pad = np.pad(a, 1)
            a = np.asarray(Image.fromarray((pad * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)),
                           np.float32) / 255
        return a

    sheets.style = style
    return dict(style=orig)


# Fonts whose digits break into dots or pixel blocks when the stroke is thinned (stroke -1, MinFilter) at the sizes of
# the stills: file name -> the thinnest stroke allowed. 19 families found by an audit of
# the generated digits, plus Fuggles, HerrVonMuellerhoff and ShadowsIntoLightTwo found by looking at the digits at stroke -1. Real
# pens never leave a digit in pieces. AmaticSC is a hairline face that stays in blocks at stroke 0: stroke 1.
DOT_FONTS = {n: 0 for n in (
    "Birthstone-Regular.ttf", "ComingSoon-Regular.ttf", "Corinthia-Regular.ttf", "EduAUVICWANTPre[wght].ttf",
    "EduTASBeginner[wght].ttf", "GrapeNuts-Regular.ttf", "Kapakana[wght].ttf", "MeowScript-Regular.ttf",
    "NothingYouCouldDo.ttf", "OoohBaby-Regular.ttf", "PlaywriteCZ[wght].ttf", "SendFlowers-Regular.ttf",
    "ShadowsIntoLight.ttf", "ShadowsIntoLightTwo-Regular.ttf", "SquarePeg-Regular.ttf", "Yellowtail-Regular.ttf",
    "Yomogi-Regular.ttf", "YujiHentaiganaAkebono-Regular.ttf", "YuyuShort-Regular.ttf", "Fuggles-Regular.ttf",
    "HerrVonMuellerhoff-Regular.ttf")}
DOT_FONTS["AmaticSC-Regular.ttf"] = 1


NOTE_WORDS = ("dice rolls test seed entropy notes page date total check done again new start roll count list "
              "game set round score sum mean even odd").split()


def add_context(img, out, mrng, w, res, m=None):
    """Other handwritten content in the free bands above, below and (option context_side) right of the dice block
    (never over it): lines of notes, dates, counts, tallies, and (option context_table) frequency tables."""
    m = m or {}
    a = np.asarray(img, np.float32) / 255
    H, W = a.shape[:2]
    boxes = [r["box"] for r in out["rolls"] if r["box"]] + out["labels"] + out["text"]
    if out.get("grid_box"):
        boxes.append(out["grid_box"])
    x0b, x1b = min(b[0] for b in boxes), max(b[2] for b in boxes)
    y0, y1 = min(b[1] for b in boxes), max(b[3] for b in boxes)
    hs = sorted(b[3] - b[1] for b in (r["box"] for r in out["rolls"] if r["box"]))
    h = hs[len(hs) // 2] if hs else 30
    out.setdefault("context", [])
    used_notes = set()
    legacy = bool(m.get("legacy_defects"))
    n_rolls = None if legacy else len(out["rolls"])   # what a count note on the sheet states
    freq = None if legacy else [sum(1 for r in out["rolls"] if r["v"] == f) for f in range(1, 7)]
    bands = [(0.04 * W, 0.96 * W, 0.04 * H, y0 - 0.6 * h), (0.04 * W, 0.96 * W, y1 + 0.8 * h, 0.96 * H)]
    if mrng.random() < m.get("context_side", 0.0) and 0.96 * W - (x1b + 1.5 * h) > 6 * h:
        bands.append((x1b + 1.5 * h, 0.98 * W, y0, y1))
    for bx0, bx1, top, bot in bands:
        if bot - top > 8 * h and mrng.random() < m.get("context_table", 0.0):
            tb = context_table(a, out, mrng, w, bx0, top, bot, h, freq)
            if tb is not None:
                top = tb + h
        if bot - top > 6 * h and mrng.random() < m.get("words_list", 0.0):
            wb = words_list(a, out, mrng, w, res, bx0, bx1, top, bot, h)
            if wb is not None:
                top = wb + h
        step = h * mrng.uniform(1.4, 2.0)
        n = int((bot - top) / step)
        if n <= 0:
            continue
        nl = n if m.get("context_fill") else min(n, int(mrng.integers(1, m.get("context_lines", 8) + 1)))
        for k in range(nl):
            cy = top + step * (k + 0.5)
            x = bx0 + mrng.uniform(0.02, 0.16) * W if bx0 < 0.1 * W else bx0
            kind = mrng.random()
            if m.get("plain_context"):
                s = plain_note(mrng, n_rolls)
                if s in used_notes or len(used_notes) >= m.get("max_notes", 99):
                    continue
                used_notes.add(s)
                hh = h * mrng.uniform(*m.get("note_scale", [0.7, 1.05]))
                b, xe = w.text(a, s, x, cy, hh, mrng)
                if b and xe < bx1 + 0.3 * W:
                    out["context"].append(b)
                continue
            if kind < 0.55:   # a line of words
                s = " ".join(NOTE_WORDS[int(mrng.integers(len(NOTE_WORDS)))] for _ in range(int(mrng.integers(2, 9))))
                if mrng.random() < 0.3:
                    s = s.capitalize()
            elif kind < 0.75:   # numbers: a date, a count, a sum
                s = mrng.choice([f"{mrng.integers(1, 29)}/{mrng.integers(1, 13)}/{mrng.integers(18, 27)}",
                                 f"n = {count(mrng.choice([50, 99, 100]), n_rolls)}",
                                 f"total {count(mrng.integers(150, 360), n_rolls)}",
                                 f"{mrng.integers(1, 7)} x {mrng.integers(1, 30)} = {mrng.integers(1, 180)}"])
            else:   # a tally line: a face and its count as strokes
                s = f"{mrng.integers(1, 7)}: " + "".join("1" for _ in range(int(mrng.integers(3, 12))))
            hh = h * mrng.uniform(0.7, 1.05)
            b, xe = w.text(a, s, x, cy, hh, mrng)
            if b and xe < bx1 + 0.3 * W:
                out["context"].append(b)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def count(drawn, n):
    """The roll count a note states: the sheet's real number of rolls n; the drawn value (legacy) when n is None."""
    return drawn if n is None else n


def plain_note(mrng, n=None):
    """One short note a dice-sheet writer plausibly adds next to the rolls. A count in it (n =, total, rolls, Dice 1-,
    rolls 1-) is the sheet's real number of rolls n; with n None the counts are drawn in {50, 99, 100} as before.
    The random draws are the same in both cases."""
    s = _plain_note(mrng, n)
    return s if n is None else re.sub(r"^(Dice 1-|rolls 1-)\d+$", lambda g: g.group(1) + str(n), s)


def _plain_note(mrng, n):
    k = mrng.random()
    if k < 0.3:
        return str(mrng.choice(["Dice", "dice rolls", "Rolls", "D6", "Seed", "seed rolls", "Dice 1-99", "rolls 1-50",
                                "New seed", "Wallet", "Backup"]))
    if k < 0.6:
        d, mo, y = mrng.integers(1, 29), mrng.integers(1, 13), mrng.integers(18, 27)
        return str(mrng.choice([f"{d}/{mo}/{y}", f"{d}.{mo}.20{y}", f"{mo}/{d}/20{y}"]))
    if k < 0.85:
        return str(mrng.choice([f"n = {count(mrng.choice([50, 99, 100]), n)}",
                                f"total {count(mrng.choice([50, 99, 100]), n)}",
                                f"{count(mrng.choice([50, 99]), n)} rolls", f"#{mrng.integers(1, 6)}"]))
    return str(mrng.choice(["ok", "checked", "done", "x2 checked"]))


def words_list(a, out, mrng, w, res, x0, x1, top, bot, h):
    """Numbered BIP39 words (12 or 24) in 2 or 3 columns from (x0, top); returns the bottom, or None if no room."""
    H, W = a.shape[:2]
    n = int(mrng.choice([12, 24]))
    cols = int(mrng.choice([2, 3]))
    rows = (n + cols - 1) // cols
    hh = h * mrng.uniform(0.6, 0.9)
    step = hh * mrng.uniform(1.4, 1.9)
    if top + rows * step > bot:
        rows = int((bot - top) / step)
        if rows < 3:
            return None
    x = x0 + mrng.uniform(0.02, 0.12) * W
    cw = max(8 * hh, (min(x1, 0.97 * W) - x) / cols)
    fmt = mrng.choice(["{k}) {w}", "{k}. {w}", "{k} {w}", "{k}- {w}"])
    upper = mrng.random() < 0.4
    words = res["words"]
    for c in range(cols):
        for r in range(rows):
            k = c * rows + r + 1
            if k > n:
                break
            wd = words[int(mrng.integers(len(words)))]
            s = fmt.format(k=k, w=wd.upper() if upper else wd)
            b, _ = w.text(a, s, x + c * cw, top + (r + 0.5) * step, hh, mrng)
            if b:
                out["context"].append(b)
    return top + rows * step


def context_table(a, out, mrng, w, x, top, bot, h, freq=None):
    """A hand-drawn frequency table (header, faces 1-6, tally strokes, counts) from (x, top); returns its bottom.
    freq: the real number of rolls of each face 1-6 on the sheet, written as the counts (and tallied, the strokes
    drawn closer when they would not fit); None: counts drawn in 3-21 unrelated to the rolls (legacy)."""
    H, W = a.shape[:2]
    rh = h * mrng.uniform(1.3, 1.8)
    cw = [h * mrng.uniform(2.2, 3.5), h * mrng.uniform(4.5, 7), h * mrng.uniform(2.5, 3.5)]
    x = x + mrng.uniform(0.02, 0.2) * W
    if x + sum(cw) > 0.97 * W or top + 7.5 * rh > bot:
        return None
    dk = mrng.uniform(0.6, 0.95)
    lw = int(mrng.choice([1, 2, 2]))
    xs = np.cumsum([x] + cw)
    for r in range(8):
        if r == 0 or r == 1 or r == 7 or mrng.random() < 0.6:
            sheets.pen_line(a, (xs[0] - 3, top + r * rh), (xs[-1] + 3, top + r * rh), mrng, lw, w.color, dk)
    for c in range(4):
        if c in (0, 3) and mrng.random() < 0.4:
            continue
        sheets.pen_line(a, (xs[c], top - 3), (xs[c], top + 7 * rh + 3), mrng, lw, w.color, dk)
    hd = [mrng.choice(["Face", "Dice", "x", "Score"]), mrng.choice(["Tally", "Tally marks", "Count"]),
          mrng.choice(["f", "Freq", "Total", "n"])]
    for c, s in enumerate(hd):
        b, _ = w.text(a, s, xs[c] + 0.2 * h, top + 0.5 * rh, h * 0.75, mrng)
        if b:
            out["context"].append(b)
    for f in range(1, 7):
        cy = top + (f + 0.5) * rh
        k = int(mrng.integers(3, 22))
        if freq is not None:
            k = freq[f - 1]
        for s, xx in ((str(f), xs[0] + 0.35 * cw[0]), (str(k), xs[2] + 0.25 * cw[2])):
            b, _ = w.text(a, s, xx, cy, h * 0.8, mrng)
            if b:
                out["context"].append(b)
        tx, sp = xs[1] + 0.3 * h, h * mrng.uniform(0.3, 0.42)
        lw_t = 1 if h < 34 else lw
        if freq is not None and k > 0:   # the real tally always fits in its column
            room = xs[2] - 0.3 * h - tx
            sp = min(sp, max(room / (k - 0.1 * (k // 5) + 0.5), 0.12 * h))
        for g in range(k):   # tally strokes, every fifth across the four before it
            if g % 5 == 4:
                sheets.pen_line(a, (tx - 4.3 * sp, cy + 0.25 * h), (tx - 0.2 * sp, cy - 0.25 * h), mrng, lw_t,
                                w.color, dk)
                tx += 0.9 * sp
            else:
                sheets.pen_line(a, (tx, cy - 0.38 * h), (tx + mrng.normal(0, 0.05) * h, cy + 0.38 * h), mrng, lw_t,
                                w.color, dk)
                tx += sp
            if tx > xs[2] - 0.3 * h:
                break
    return top + 7 * rh


def back_page(size, mrng, w, res, n=None):
    """Ink (0-1) of the other side of the sheet: lines of rolls, words and notes in the same hand, mirrored."""
    W, H = size
    a = np.ones((H, W, 3), np.float32)
    h = mrng.uniform(26, 44)
    y = mrng.uniform(0.05, 0.15) * H
    while y < 0.92 * H:
        k = mrng.random()
        if k < 0.4:
            s = " ".join("".join(str(v) for v in mrng.integers(1, 7, 5)) for _ in range(int(mrng.integers(2, 5))))
        elif k < 0.7:
            s = " ".join(res["words"][int(mrng.integers(len(res["words"])))] for _ in range(int(mrng.integers(1, 4))))
        else:
            s = plain_note(mrng, n)
        w.text(a, s, mrng.uniform(0.05, 0.25) * W, y, h * mrng.uniform(0.8, 1.1), mrng)
        y += h * mrng.uniform(1.4, 2.4)
    return np.fliplr(np.clip(1 - a.mean(2), 0, 1))


def paper_marks(pg, mrng, m, back_ink=None):
    """Show-through of the back, fold creases, spiral holes, on the page (float RGB 0-255)."""
    import cv2
    ph, pw = pg.shape[:2]
    paper = np.percentile(pg.mean(2), 90)
    if mrng.random() < m.get("show_through", 0.0):
        if back_ink is not None and back_ink.shape == (ph, pw):
            back = back_ink
        else:
            ink = np.clip(1 - pg.mean(2) / max(paper, 1), 0, 1)
            back = np.fliplr(np.roll(ink, (int(mrng.integers(-80, 80)), int(mrng.integers(-80, 80))), (0, 1)))
        back = cv2.GaussianBlur(back.astype(np.float32), (0, 0), mrng.uniform(1.5, 4))
        pg = pg * (1 - m.get("show_through_scale", 1.0) * mrng.uniform(0.05, 0.18) * back)[..., None]
    if mrng.random() < m.get("creases", 0.0):
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        for _ in range(int(mrng.integers(1, 3))):
            t = mrng.uniform(0, np.pi)
            px, py = mrng.uniform(0.2, 0.8) * pw, mrng.uniform(0.2, 0.8) * ph
            d = (xx - px) * np.cos(t) + (yy - py) * np.sin(t)
            line = np.exp(-(d / mrng.uniform(1.0, 2.5)) ** 2)
            side = np.where(d > 0, mrng.uniform(-0.04, 0.04), 0)
            pg = pg * (1 - mrng.uniform(0.04, 0.12) * line + side)[..., None]
    if mrng.random() < m.get("spiral", 0.0):
        left = mrng.random() < 0.7
        r, gap, off = mrng.uniform(6, 10), mrng.uniform(28, 40), mrng.uniform(18, 30)
        mask = np.zeros((ph, pw), np.uint8)
        n = int((ph if left else pw) / gap)
        for k in range(n):
            c = (int(off), int(gap * (k + 0.5))) if left else (int(gap * (k + 0.5)), int(off))
            cv2.circle(mask, c, int(r), 255, -1)
        hole = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.0)
        pg = pg * (1 - 0.8 * hole)[..., None]
    return pg


# ---------------------------------------------------------------- scene

def smooth_noise(mrng, h, w, cell, aniso=(1, 1)):
    gh, gw = max(2, int(h / cell / aniso[0]) + 2), max(2, int(w / cell / aniso[1]) + 2)
    n = mrng.normal(0, 1, (gh, gw)).astype(np.float32)
    import cv2
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


def table(mrng, h, w):
    """Background texture in frame pixels (float RGB 0-255)."""
    return table_kind(mrng, h, w, None)


def table_kind(mrng, h, w, kind=None):
    import cv2
    if kind is None:
        kind = mrng.choice(["wood", "desk", "cloth", "dark"], p=[0.35, 0.35, 0.15, 0.15])
    if kind == "wood":
        base = np.array([mrng.uniform(90, 190), mrng.uniform(60, 140), mrng.uniform(30, 90)])
        ang = mrng.uniform(0, 180)
        g = smooth_noise(mrng, h, w, 6, (1, 25)) * 0.6 + smooth_noise(mrng, h, w, 40) * 0.4
        g = np.sin(g * mrng.uniform(3, 8)) * 0.5 + smooth_noise(mrng, h, w, 3) * 0.15
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.5)
        g = cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        a = base[None, None] * (1 + 0.18 * g[..., None])
    elif kind == "desk":
        v = mrng.uniform(150, 245)
        base = np.array([v, v * mrng.uniform(0.95, 1.02), v * mrng.uniform(0.9, 1.02)])
        a = base[None, None] * (1 + 0.04 * smooth_noise(mrng, h, w, 60)[..., None])
    elif kind == "cloth":
        base = mrng.uniform(40, 200, 3)
        g = smooth_noise(mrng, h, w, 2) * 0.5 + smooth_noise(mrng, h, w, 30) * 0.5
        a = base[None, None] * (1 + 0.12 * g[..., None])
    else:
        v = mrng.uniform(20, 70)
        a = np.array([v, v, v * mrng.uniform(0.9, 1.15)])[None, None] * (1 + 0.1 * smooth_noise(mrng, h, w, 50)[..., None])
    return a.astype(np.float32), str(kind)


def scene_photo(page, crop, rng, mrng, m, hard, page_boxes, back=None, pmask=None, is_slip=False):
    import cv2
    W, H = sheets.FRAME
    pg = np.asarray(page, np.float32)
    pg = paper_marks(pg, mrng, dict(m, spiral=0.0, **m.get("slip_marks", {})) if is_slip else m, back)
    ph, pw = pg.shape[:2]
    x0, y0, x1, y1 = crop
    z0, z1 = m.get("zoom", [1.0, 1.35]) if not is_slip else m.get("slip_zoom", [1.1, 1.7])
    z = mrng.uniform(z0, z1) if not hard else mrng.uniform(max(z0, m.get("hard_zoom_min", 1.15)), z1 + m.get("hard_zoom_extra", 0.25))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ww, wh = (x1 - x0) * z, (y1 - y0) * z
    ang = np.deg2rad(mrng.normal(0, (2.0 if not hard else 3.5) * (2.0 if is_slip else 1.0)))
    persp = mrng.uniform(0.0, 0.05) if not hard else mrng.uniform(0.03, 0.08)
    cx += mrng.uniform(-0.04, 0.04) * ww
    cy += mrng.uniform(-0.03, 0.03) * wh
    v5st = {}
    if (m.get("roll_h") or m.get("frame_shift")) and not is_slip and page_boxes:
        ww, wh, cx, cy, v5st = v5_window(m, page_boxes, ww, wh, cx, cy, W, H)
    src = []
    for u, v in [(-ww / 2, -wh / 2), (ww / 2, -wh / 2), (ww / 2, wh / 2), (-ww / 2, wh / 2)]:
        u += mrng.uniform(-persp, persp) * ww
        v += mrng.uniform(-persp, persp) * wh
        src.append((cx + u * np.cos(ang) - v * np.sin(ang), cy + u * np.sin(ang) + v * np.cos(ang)))
    dst = [(0, 0), (W, 0), (W, H), (0, H)]
    cam = m.get("camera")
    if cam:   # pinhole camera (draws above kept so the scene stays the twin of a model without the key)
        src, dst, persp, ang = camera_quad(cx, cy, ww, wh, W, H, cam, hard,
                                           np.random.default_rng([int(z * 1e6), int(cx * 1e3), 7779]))
    hm = sheets.homography(src, dst)            # page -> frame
    inv = np.linalg.inv(hm)
    # gentle page bend: smooth displacement in frame pixels
    amp = m.get("bend", 6.0) * mrng.uniform(0, 1)
    dx = smooth_noise(mrng, H, W, 500) * amp
    dy = smooth_noise(mrng, H, W, 500) * amp
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    us, vs = uu + dx, vv + dy
    den = inv[2, 0] * us + inv[2, 1] * vs + inv[2, 2]
    mx = ((inv[0, 0] * us + inv[0, 1] * vs + inv[0, 2]) / den).astype(np.float32)
    my = ((inv[1, 0] * us + inv[1, 1] * vs + inv[1, 2]) / den).astype(np.float32)
    warped = cv2.remap(pg, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.remap(np.ones((ph, pw), np.float32) if pmask is None else pmask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
    inside = cv2.GaussianBlur(inside, (0, 0), 0.6)
    bg, kind = table(mrng, H, W)
    if is_slip and mrng.random() < 0.25:
        bg, kind = slipmod.placemat(mrng, H, W), "placemat"
    elif is_slip and kind in ("desk", "cloth") and mrng.random() < m.get("slip_wood", 0.0):
        bg, kind = table_kind(mrng, H, W, "wood")
    if is_slip and mrng.random() < 0.3:
        bg, _ = slipmod.cable(bg, uu, vv, mrng, W, H)
    # drop shadow of the page on the table
    sh = cv2.GaussianBlur(np.roll(inside, (int(mrng.integers(2, 9)), int(mrng.integers(-6, 7))), (0, 1)), (0, 0), 6)
    bg = bg * (1 - mrng.uniform(0.2, 0.5) * np.clip(sh - inside, 0, 1))[..., None]
    a = np.clip(warped, 0, 255) * inside[..., None] + bg * (1 - inside[..., None])
    boxes = frame_boxes(page_boxes, hm, dx, dy, W, H)
    if v5st:
        v5st["roll_h_det"] = round(float(np.median([b[3] - b[1] for b in boxes])) * 0.3, 1)   # detector input: 0.3 x
    drawn = []
    if is_slip:
        quad = [frame_point(hm, dx, dy, W, H, p) for p in [(0, 0), (pw, 0), (pw, ph), (0, ph)]]
        if mrng.random() < m.get("slip_props", 1.0):
            a, _, drawn = slipmod.props(a, inside, quad, mrng, boxes, uu, vv, strict=not m.get("allow_hidden"))
    # bend shading (light catches the slopes of the bent page)
    gx = np.gradient(dx, axis=1) + np.gradient(dy, axis=0)
    ls = m.get("light_scale", 1.0)
    a *= (1 + ls * mrng.uniform(1, 4) * gx * inside)[..., None]
    # light: gradient, soft shadow, vignetting, white balance, occasional phone/hand shadow
    yy, xx = vv / H, uu / W
    l0, l1 = (mrng.uniform(0.7, 0.95), mrng.uniform(0.05, 0.3)) if not hard else (mrng.uniform(0.45, 0.7),
                                                                                    mrng.uniform(0.2, 0.4))
    l1 *= ls
    g = l0 + l1 * (xx * mrng.uniform(-1, 1) + yy * mrng.uniform(-1, 1) + 0.5)
    sx, sy, sr = mrng.uniform(0.2, 0.8), mrng.uniform(0.2, 0.8), mrng.uniform(0.25, 0.5)
    g = g * (1 - ls * mrng.uniform(0.0, 0.25) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sr ** 2)))
    r2 = (xx - 0.5) ** 2 + (yy - 0.5) ** 2
    g = g * (1 - ls * mrng.uniform(0, 0.35) * r2 / 0.5)
    if mrng.random() < 0.3:   # soft shadow of the phone or a hand over part of the frame
        t = mrng.uniform(0, 2 * np.pi)
        d = (xx - 0.5) * np.cos(t) + (yy - 0.5) * np.sin(t) - mrng.uniform(0.1, 0.45)
        sw = mrng.uniform(*m.get("shadow_edge", [0.02, 0.08]))
        g = g * (1 - mrng.uniform(0.15, 0.4) / (1 + np.exp(-d / sw)))
    warm = mrng.normal(0, 0.06)
    tint = np.array([1 + warm, 1.0, 1 - warm * 1.5]) * mrng.uniform(0.97, 1.03, 3)
    a = a * g[..., None] * tint
    # exposure: phones expose the paper near white
    paper = np.percentile(a[inside > 0.5].mean(1), 90) if (inside > 0.5).any() else 200
    e0, e1 = m.get("exposure", [200, 245]) if not hard else m.get("exposure_hard", [130, 200])
    if is_slip and m.get("slip_exposure"):
        e0, e1 = m["slip_exposure"] if not hard else [m["slip_exposure"][0] - 30, m["slip_exposure"][1] - 20]
    a = a * (mrng.uniform(e0, e1) / max(paper, 1))
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    blur, noise, quality = (rng.uniform(0.5, 1.1), rng.uniform(2, 4), int(rng.integers(80, 93))) if not hard else (
        rng.uniform(1.1, 1.7), rng.uniform(4, 7), int(rng.integers(65, 80)))
    cap = m.get("capture")
    crng = np.random.default_rng([int(blur * 1e6), 7778])   # own draws: twin of the model without the key
    if cap and (is_slip or cap.get("pages")) and crng.random() < cap.get("p", 1.0):
        return phone_capture(img, crng, bounded(cap, boxes), hard, is_slip, mrng, blur), boxes, dict(
            scene="slip" if is_slip else "page", props=drawn, zoom=round(float(z), 3), perspective=round(float(persp), 3),
            blur=round(float(blur), 2), capture=True, hard=hard, table=kind, bend=round(float(amp), 1), **v5st)
    out = img.filter(ImageFilter.GaussianBlur(blur))
    if is_slip and mrng.random() < 0.6:   # video frame: motion blur along a random direction
        L = int(mrng.integers(3, 9))
        k = np.zeros((L, L), np.float32)
        t = mrng.uniform(0, np.pi)
        for s in np.linspace(-0.5, 0.5, 2 * L):
            k[int(round((L - 1) / 2 + s * (L - 1) * np.sin(t))), int(round((L - 1) / 2 + s * (L - 1) * np.cos(t)))] = 1
        out = Image.fromarray(cv2.filter2D(np.asarray(out), -1, k / k.sum()))
    b = np.asarray(out, np.float32) + rng.normal(0, noise, (H, W, 1))
    out = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=quality)
    st = dict(scene="slip" if is_slip else "page", props=drawn, zoom=round(float(z), 3), perspective=round(float(persp), 3), blur=round(float(blur), 2),
              noise=round(float(noise), 1), quality=quality, hard=hard, table=kind, bend=round(float(amp), 1), **v5st)
    return buf.getvalue(), boxes, st


def v5_window(m, page_boxes, ww, wh, cx, cy, W, H):
    """Model keys `roll_h` and `frame_shift` (generator v5): the camera window (centre cx, cy, size ww x wh in page
    pixels) is rescaled so that the median roll is `roll_h` = [lo, hi] detector pixels high (log-uniform; the detector
    input is 0.3 x the frame; hi is lowered to what keeps the block of rolls plus 8 % in the frame), and
    shifted about the block by a share `frame_shift` of the sheets (uniform within the room left around the block):
    the sheet then runs out of the frame on one or two sides. Own random draws. Returns the new window and the
    stats of the truth (target and clamping)."""
    rr = np.random.default_rng([int(ww * 1e3) % (1 << 31), int(cx * 1e3) % (1 << 31), 7792])
    hp = float(np.median([b[3] - b[1] for b in page_boxes]))
    bx0, by0 = min(b[0] for b in page_boxes), min(b[1] for b in page_boxes)
    bx1, by1 = max(b[2] for b in page_boxes), max(b[3] for b in page_boxes)
    aw, ah = (ww, ww * H / W) if ww / wh > W / H else (wh * W / H, wh)   # the window as camera_quad widens it
    st = {}
    if m.get("roll_h"):
        lo, hi = m["roll_h"]
        fit = max((bx1 - bx0) * 1.08 / aw, (by1 - by0) * 1.08 / ah)
        top = min(hi, 0.3 * W * hp / (fit * aw))   # the tallest median roll with the whole block in the frame
        target = float(np.exp(rr.uniform(np.log(lo), np.log(max(top, lo)))))
        f = (W * hp / (target / 0.3)) / aw   # frame scale = W / aw: roll height in the frame = hp x W / aw
        st.update(roll_h_target=round(target, 1), roll_h_clamped=bool(f < fit))
        f = max(f, fit)
        ww, wh, aw, ah = ww * f, wh * f, aw * f, ah * f
    bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
    free_x = max(0.0, (aw - (bx1 - bx0) * 1.08) / 2)
    free_y = max(0.0, (ah - (by1 - by0) * 1.08) / 2)
    if m.get("frame_shift") and rr.random() < m["frame_shift"]:
        cx, cy = bcx + rr.uniform(-1, 1) * free_x, bcy + rr.uniform(-1, 1) * free_y
        st["shifted"] = True
    else:
        cx, cy = float(np.clip(cx, bcx - free_x, bcx + free_x)), float(np.clip(cy, bcy - free_y, bcy + free_y))
    cx, cy = max(cx, 1.0), max(cy, 1.0)   # the window centre stays on the page (camera_quad seeds its draws with it)
    return ww, wh, cx, cy, st


def camera_quad(cx, cy, ww, wh, W, H, cam, hard, g):
    """Model key `camera`: the framed window (centre cx, cy, size ww x wh in page pixels) seen by a pinhole camera.
    The window is first widened to the 3:4 frame (never stretched), then the page plane is tilted by an angle drawn
    from a half-normal law (sd "tilt_sd" degrees, "tilt_sd_hard" for hard photos, at most "tilt_max") about an axis of
    random direction in the page plane, rotated in its plane (normal law, sd "rot_sd" / "rot_sd_hard" degrees) and
    projected with a field of view drawn in "fov" (degrees, horizontal); the projected window is scaled and centred
    to fill the frame (share "fill" of the frame, default [0.97, 1.03]) with a small offset ("offset", share of the
    frame, default 0.03). Returns src (page points), dst (frame points), the keystone ratio and the rotation."""
    if ww / wh > W / H:
        wh = ww * H / W
    else:
        ww = wh * W / H
    sd = cam.get("tilt_sd_hard", 10.0) if hard else cam.get("tilt_sd", 7.0)
    tilt = np.deg2rad(min(abs(g.normal(0, sd)), cam.get("tilt_max", 25.0)))
    phi = g.uniform(0, 2 * np.pi)
    rot = g.normal(0, cam.get("rot_sd_hard", 3.0) if hard else cam.get("rot_sd", 2.0))
    if "rot_max" in cam:   # cap in degrees (v5: sd 6, at most 20)
        rot = float(np.clip(rot, -cam["rot_max"], cam["rot_max"]))
    if "rot" in cam:   # angle given
        rot = float(cam["rot"])
    rot = np.deg2rad(rot)
    fov = np.deg2rad(g.uniform(*cam.get("fov", [55, 70])))
    f = (ww / 2) / np.tan(fov / 2)   # focal length in page pixels: the window spans the field of view
    k = np.array([np.cos(phi), np.sin(phi), 0.0])   # tilt axis in the page plane (Rodrigues)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(tilt) * K + (1 - np.cos(tilt)) * K @ K
    cr, sr = np.cos(rot), np.sin(rot)
    src, pts = [], []
    for u, v in [(-ww / 2, -wh / 2), (ww / 2, -wh / 2), (ww / 2, wh / 2), (-ww / 2, wh / 2)]:
        src.append((cx + u, cy + v))
        q = R @ np.array([u, v, 0.0]) + np.array([0, 0, f])
        x, y = f * q[0] / q[2], f * q[1] / q[2]
        pts.append((x * cr - y * sr, x * sr + y * cr))
    pts = np.array(pts)
    lo, hi = pts.min(0), pts.max(0)
    s = g.uniform(*cam.get("fill", [0.97, 1.03])) * min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
    off = cam.get("offset", 0.03)
    c = (lo + hi) / 2
    dst = [(W / 2 + (p[0] - c[0]) * s + g.uniform(-off, off) * W, H / 2 + (p[1] - c[1]) * s + g.uniform(-off, off) * H)
           for p in pts]
    sides = [np.hypot(*(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    key = max(sides[0] / sides[2], sides[2] / sides[0], sides[1] / sides[3], sides[3] / sides[1])
    return src, dst, float(key - 1), float(rot)


def bounded(cap, boxes):
    """The capture settings with the reduction limited (key "min_roll"): the median roll keeps at least that many pixels of height at the low resolution."""
    if not cap.get("min_roll"):
        return cap
    top = max(1.0, float(np.median([b[3] - b[1] for b in boxes])) / cap["min_roll"])
    return dict(cap, down=[min(v, top) for v in cap.get("down", [1.6, 2.6])])


def phone_capture(img, crng, cap, hard, is_slip, mrng, blur):
    """Low-resolution phone or video capture (model key `capture`): optics blur and motion blur at full size,
    reduction, sensor noise, bilateral denoising, unsharp mask, JPEG at low resolution, upscale, JPEG 92."""
    import cv2
    W, H = img.size
    a = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), blur * 0.7)
    if is_slip and crng.random() < 0.6:   # motion blur along a random direction
        L = int(crng.integers(3, 9))
        k = np.zeros((L, L), np.float32)
        t = crng.uniform(0, np.pi)
        for s in np.linspace(-0.5, 0.5, 2 * L):
            k[int(round((L - 1) / 2 + s * (L - 1) * np.sin(t))), int(round((L - 1) / 2 + s * (L - 1) * np.cos(t)))] = 1
        a = cv2.filter2D(a, -1, k / k.sum())
    d = crng.uniform(*cap.get("down", [1.6, 2.6]))
    w, h = int(round(W / d)), int(round(H / d))
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    n0, n1 = cap.get("noise", [1.5, 4])
    a = a + crng.normal(0, crng.uniform(n0, n1) * (1.6 if hard else 1.0), (h, w, 1))
    a = np.clip(a, 0, 255).astype(np.uint8)
    s0, s1 = cap.get("denoise", [8, 20])
    a = cv2.bilateralFilter(a, 5, crng.uniform(s0, s1), 3)
    amt = crng.uniform(*cap.get("sharpen", [0, 0.6]))
    if amt > 0:
        f = a.astype(np.float32)
        a = np.clip(f + amt * (f - cv2.GaussianBlur(f, (0, 0), 1.2)), 0, 255).astype(np.uint8)
    q0, q1 = cap.get("quality", [55, 85])
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=int(crng.integers(q0, q1 + 1)))
    low = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    up = low.resize((W, H), Image.BICUBIC)
    buf = io.BytesIO()
    up.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def frame_point(hm, dx, dy, W, H, p):
    q = np.array([p[0], p[1], 1.0]) @ hm.T
    u, v = q[0] / q[2], q[1] / q[2]
    ui, vi = int(np.clip(u, 0, W - 1)), int(np.clip(v, 0, H - 1))
    return (float(u - dx[vi, ui]), float(v - dy[vi, ui]))


def frame_boxes(page_boxes, hm, dx, dy, W, H):
    """Page boxes mapped to frame boxes (homography, bend displacement undone)."""
    boxes = []
    for bx in page_boxes:
        q = np.array([frame_point(hm, dx, dy, W, H, p) for p in
                      [(bx[0], bx[1]), (bx[2], bx[1]), (bx[2], bx[3]), (bx[0], bx[3])]])
        boxes.append([float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())])
    return boxes
