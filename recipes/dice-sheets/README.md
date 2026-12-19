# Dice sheets: synthetic stills of handwritten dice rolls

This recipe generates camera stills of dice rolls written by hand (digits 1 to
6) on sheets and on small slips of paper, with exact labels: the value and the
box of every roll, the hidden rolls, the BIP39 mnemonic the rolls give, and
its BIP32 fingerprint. I use it to train and to test a reader of dice rolls
for a signing device: a user rolls a die 50 or 99 times, writes the results
down, and points the camera at the sheet.

Everything is synthetic except the handwriting samples and the backgrounds:

- **Writers.** Each still has one writer: a handwriting font, EMNIST digits,
  or a writer of NIST Special Database 19 (digits and letters of the same
  person).
- **Pages (40 % of the stills).** A sheet of paper (plain, ruled, squared, a
  hand-drawn grid, or a printed card of my own design) with 50 or 99 rolls in
  rows or columns, row labels, a title, short notes, sometimes a frequency
  table or a numbered word list, paper marks (show-through from the back,
  creases, spiral holes), on a table, seen by a pinhole camera with a
  realistic tilt.
- **Slips (60 %).** A small slip with the rolls in groups of five and often a
  numbered word list below, written onto one of 42 generated photos of a
  blank slip held in hand or lying on a table. Rolls under a thumb or an
  object are marked as hidden.
- **Capture.** Light gradients, blur, sensor noise, and on 60 % of the slips
  a low-resolution phone or video capture (reduction, noise, denoising,
  sharpening, JPEG), then a 960 × 1280 JPEG like the camera of the device.

![Generated stills](examples/stills.png)

## Contents

| Path | Role |
|---|---|
| `generate.py` | command line: stills with their truth, detector pages, digit crops |
| `generator/` | the generator: `sheets.py` (writers, paper, layouts, camera), `model.py` (scene, slips, writer changes, configuration keys), `slip.py`, `card.py`, `scene_bg.py` (writing onto a background photo), `crops.py`, `appearance.py` (optional appearances added before the crops are cut) |
| `config/default.json` | the configuration I use (every key is described at the top of `generator/model.py`) |
| `backgrounds/` | 42 generated photos of a blank slip (WebP), their slip outline (`index.json`), visible-paper masks, the list of ids in use (`ok.txt`) and the prompt of each one (`prompts.json`) |
| `make_backgrounds.py` | prompts and generation of new backgrounds |
| `data/font_blocklist.txt` | 127 handwriting fonts not used as writers (decorative, stencil, 3D or print-like digits) |
| `data/nist_screened_1to6.npy` | indices of the NIST digit samples 1 to 6 kept as writers' digits |
| `data/nist_assets.sha256` | digests of the NIST files made by `prepare_nist.py` |
| `prepare_nist.py` | NIST digits, letters and writer lists in the layout the generator reads |
| `fetch_print_fonts.py` | the four DejaVu fonts of the printed card |
| `pyproject.toml`, `uv.lock` | pinned Python environment |

## Environment

Python 3.12 with numpy 2.5.5, Pillow 13.0.0, opencv-python-headless
5.1.0.95 and embit 0.8.0, pinned in `pyproject.toml` and `uv.lock`. Pillow
draws the fonts and resizes every glyph: another version changes the pixels.

```bash
cd recipes/dice-sheets && uv sync && cd ../..
PY=recipes/dice-sheets/.venv/bin/python   # run every command from the root of the repository
```

Memory: about 1.3 GB per generating process (the NIST arrays are read
through memory maps) and about 7 GB for `haller.nist prepare` with 4
processes. Disk: about 2.3 GB of downloads, 1.25 GB for the intermediate
`nist.npz`, 1.5 GB of prepared assets; a still takes about 0.15 MB, a
detector page about 0.06 MB.

## Step 1: assets

None of these files is redistributed here; each one comes from its official
source and is checked by SHA-256. Every download goes through
`haller/sources.py` (`--mirror DIR` or `HALLER_SOURCES_MIRROR` reads a local
copy of the sources, `--offline` forbids downloads).

```bash
A=$PWD/work/assets; mkdir -p $A
# handwriting fonts (287 files, data/fonts.sha256, SIL OFL 1.1 or Apache 2.0)
$PY -m haller.fonts $A/fonts
# EMNIST byclass, training split (official archive, 562 MB)
$PY -m haller.emnist $A/EMNIST.npz --download work/dl
# NIST SD19 (by_write.zip and by_class.zip, 1.6 GB), then digits, letters and writer lists
$PY -m haller.nist download work/nist && $PY -m haller.nist prepare work/nist --processes 4
$PY recipes/dice-sheets/prepare_nist.py work/nist/nist.npz $A
# DejaVu fonts of the printed card (Debian packages 2.37-8)
$PY recipes/dice-sheets/fetch_print_fonts.py $A/print_fonts
```

`prepare_nist.py` checks its outputs against `data/nist_assets.sha256`. The
NIST writers of the forms f2100 to f2599 (`writers_heldout.txt`) never
write training stills; I use them for evaluation sets.

## Step 2: generate

```bash
# a small example: 8 stills with their truth
$PY recipes/dice-sheets/generate.py stills work/stills --assets $A --seed 1 --end 8
# detector pages (50 per file) and digit crops
$PY recipes/dice-sheets/generate.py pages work/pages --assets $A --seed 9760 --start 0 --end 8000
$PY recipes/dice-sheets/generate.py crops work/crops/crops --assets $A --seed 9960 --start 0 --end 3000
# optional (experiment): appearances that the scenes do not draw (separators between rolls, struck rolls,
# marker, faint pencil, video ghosting), on the shares of config/appear.json
# $PY recipes/dice-sheets/generate.py crops work/crops/crops_app --assets $A --seed 10060 --start 0 --end 3000 --appear recipes/dice-sheets/config/appear.json
# evaluation pages written by held-out NIST writers
$PY recipes/dice-sheets/generate.py pages work/val --assets $A --seed 9860 --end 600 --writers writers_heldout.txt
```

Every still depends only on the seed and its index. Split a large run into
slices (`--start`, `--end`) and run one process per slice: the result is the
same. A chunk file that already exists is skipped, so a stopped run resumes.
The seeds above are those of my training data (8,000 detector pages, 600
evaluation pages, crops from 3,000 stills).

## Outputs and labels

`stills` writes `NNNNN.jpg` (960 × 1280) and `NNNNN.json`. The fields of the
JSON truth:

| Field | Content |
|---|---|
| `seed`, `index`, `split` | what the still depends on (`split` is always `train`) |
| `layout` | `slip`, `card`, `hand_grid`, `squared`, `plain_spaced`, `plain_tight`, `columns`, or `printed_grid` with the configuration key `pages_v4` |
| `n`, `sequence` | number of rolls and the rolls as a string of digits, in reading order (`order`: `rows` or `columns`) |
| `mnemonic`, `fingerprint` | the BIP39 words of the rolls as SeedSigner computes them (SHA-256 of the string; 50 rolls give 12 words, 99 give 24) and the BIP32 fingerprint of that mnemonic without passphrase |
| `rolls` | value `v` and `box` [x0, y0, x1, y1] of every roll on the drawn sheet |
| `photo.rolls` | the box of every roll in the still, in pixels, same order |
| `photo.hidden` | indices of the rolls hidden by a thumb or an object, or cut by the frame (slips on a background photo) |
| `photo` (other keys) | the scene (`page`, `slip_bg`: a slip written onto a background photo, `background` its id) and the capture settings drawn (zoom, perspective, blur, noise, JPEG quality, `capture` for the phone or video capture, `hard` for the harder photos) |
| `labels`, `text`, `context` | boxes of the row labels, titles, notes and word lists on the drawn sheet (not rolls) |
| `crop` | the window of the drawn sheet that the camera frames ([x0, y0, x1, y1]) |
| `empty_boxes`, `card`, `grid_box` | empty boxes of a grid or card; size and box of the printed card |
| `writer` | writer kind (`font`, `emnist`, `nist`), font file, slant, pen stroke and colour |

`pages` and `crops` write NumPy archives for training; their format is at
the top of `generate.py`. Rolls hidden in the scene, or whose centre is
outside the still, are left out of the detector targets and of the crops.

## How the configuration was chosen

I tuned the configuration in rounds: change one thing, generate, and compare
the stills with public photos of real dice sheets, both by image statistics
and by forced-choice tests (can a fresh judge tell a generated still or digit
crop from a real one?). A change was kept only if it helped or was neutral.
The keys that did not help are still in `generator/model.py` and are off in
`config/default.json`. `config/default.json` is the state of that work; I
will update it when the generator improves.

## Backgrounds

The 42 backgrounds were generated with OpenAI's gpt-image-2 model from the
prompts in `backgrounds/prompts.json` (`make_backgrounds.py prompts --seed 11`
for the first 16 kept, `--seed 14 --plain --first 40 --size 1536x2048` for
the next 25, one test prompt `bg900`), then checked by eye one by one: no
text, no logo, no face, blank slip found. Make new ones with:

```bash
$PY recipes/dice-sheets/make_backgrounds.py prompts work/bg/prompts.json --seed 1 --plain --size 1536x2048
OPENAI_API_KEY=... $PY recipes/dice-sheets/make_backgrounds.py generate work/bg/prompts.json work/bg
$PY recipes/dice-sheets/generator/scene_bg.py index work/bg   # then look at check_*.jpg and list the good ids in ok.txt
```

and point `scene_bg.dir` of a copy of the configuration to `work/bg`.

The published files are WebP at quality 92, re-encoded from the PNG files
the model returned (139 MB in PNG). The slip outlines and masks were
measured on the PNG files. With the WebP files the slips get the same
writing, the same boxes and the same truth; the pixels of the background
differ slightly from mine (see "Reproducibility").

## Reproducibility

The generator is deterministic: the same seed, index, configuration, assets
and library versions give the same bytes. I checked this recipe, run from a
fresh checkout with assets fetched by the commands above, against the
generator I used for my own training data:

- 12 stills (seed 9760, indices 0-11: 2 cards, 5 other pages, 5 slips on
  background photos) are byte-identical, JPEG and truth, when the recipe
  reads the original PNG backgrounds.
- With the published WebP backgrounds, the 7 pages stay byte-identical and
  the 5 slips keep the same truth and boxes; their pixels differ by about 1
  grey level on average (at most 16 levels, on less than 0.1 % of the
  pixels).
- The first 8 detector pages of my training set (seed 9760) are identical
  (inputs, targets and metadata) when generated from the PNG backgrounds;
  with the WebP backgrounds the 4 slip pages differ by at most 6 grey levels
  and keep identical targets.
- The NIST files made by `prepare_nist.py` from the official archives match
  `data/nist_assets.sha256`, and EMNIST and the fonts match their published
  digests.
- On a second machine with a different processor, the same commands gave
  box coordinates that differ in the 13th significant digit and a few pixels
  that differ by up to 6 grey levels (mean difference under 0.1 level):
  OpenCV and NumPy round differently on different CPU instruction sets. The
  stills are interchangeable, not bit-identical, across machines.

The printed card uses the DejaVu fonts of Debian 2.37-8. Other builds of
these fonts may draw the card text differently.

## Known limits

- In the truth of a slip, `writer` describes the writer drawn for the page
  before the slip scene replaced it: slips are written by NIST writers
  (`slip_nist`), whatever `writer.kind` says. The same holds for the writer
  column of the crops metadata.
- The stills are easier to read than real photos of dice sheets. On a small
  set of public real photos, a reader trained on this data made several
  times more digit errors than on generated slips. The remaining gap is in
  the handwriting itself (faint pencil, blurred or ghosted video frames,
  adult handwriting on slips) more than in layout or camera.
- The slips repeat one template (two blocks of 5-digit rows and a word
  list). Real users write in many more ways.
- NIST digits come from scanned forms; some of their shapes (open 4,
  hooked 5, 6 like a C) are rare on real dice sheets. Ink is evenly grey and
  light is flat compared with real photos.
- Only six-sided dice (digits 1-6). The camera faces the sheet (tilt up to
  25 degrees) and the sheet is nearly upright (in-plane rotation of a few
  degrees): rotated or curled sheets are not generated.
- The NIST, EMNIST and font downloads are large (about 2.3 GB) for a
  generator of this size.

## Licenses

- Code, configuration, `data/` and the backgrounds: MIT License of this
  repository. The backgrounds are images generated with gpt-image-2; I
  publish them under the same terms.
- `data/nist_screened_1to6.npy` holds indices into the NIST digit samples,
  not images. I chose them by reading the NIST digits with a digit
  classifier of mine (digits read with high confidence; 6 with a closed
  loop); the classifier is not part of this recipe. To use every NIST
  sample, remove `nist_screen` from a copy of the configuration.
- NIST Special Database 19 and EMNIST: NIST Standard Reference Data, not
  redistributed here; NIST asks to be credited as the source (see
  `NOTICE.md` of this repository).
- Handwriting fonts from Google Fonts: SIL Open Font License 1.1 or Apache
  License 2.0 (`LICENSES.json` written by `haller.fonts`). DejaVu fonts:
  Bitstream Vera license and DejaVu changes.
