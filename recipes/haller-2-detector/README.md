# Haller-2 detector: recipe from scratch to the int16 weights

This recipe rebuilds the word detector of Haller-2. The detector is the
network that, in a camera still of a handwritten seed backup, finds the seed
words, their numbers, the fingerprint line, the Word Check Code (WCC) line,
the cards, and the crossed-out or extra text. The recipe goes from public
sources to the quantized weights read by the SeedSigner engine:

1. download the external inputs from their official sources;
2. generate the training pages (about 276,000 per epoch): simulated pages,
   some composed on real photos of blank paper and cards, some written with
   real handwritten words, plus windows of the GNHK pages;
3. train six detectors from scratch (the *teacher ensemble*);
4. compute the averaged output maps of the ensemble on every training page;
5. train one *student* detector from one member of the ensemble, on the ground
   truth and on the ensemble maps;
6. quantize the student per channel to int16;
7. measure its height calibration factor;
8. export the weights.

Training does not reproduce the same bits (GPU arithmetic, see
[Reproducibility](#reproducibility)); every other step is deterministic and
checked by SHA-256. The float weights of the published student and its
activation ranges are in `data/`: steps 6 to 8 rebuild the published weights
byte for byte from them.

**The published weights were trained on more photos than this recipe can
give you.** The training part of the pages composed on photos used 108 photos
of blank paper and notebooks and 156 card variants. 15 of these photos and 16
of these variants show printed matter of third parties (an advertisement, a
book cover, a product label) and are not published. The published archive
holds 144 photos and 233 variants: the training part listed in
`data/photo_*_train.txt` (93 and 140), and the photos kept for measurements,
which never enter training. Shards made from the published inputs differ from
the original ones for these two families (about 8 % of the pages); a rebuild
from this recipe gives a detector close to the published one, not the same.

## Contents

| Path | Role |
|---|---|
| `generator/` | page generators, variety log, audit and filter (Python, CPU) |
| `make_shards.sh` | generates shards of 1,000 pages, audits and filters them |
| `fetch_print_fonts.py` | system fonts of the printed text (Debian packages, by SHA-256) |
| `fetch_card_templates.py` | renders the 25 printed card templates from their sources |
| `data/card_templates/` | our annotations of the card templates (write boxes, printed text) |
| `data/photo_supports_train.txt`, `data/photo_cards_train.txt` | photos of the training part of the photo families |
| `data/photo_inputs.sha256` | manifest of the archive of photos of blank paper and cards |
| `data/haller-2-detector-float.npz` | float weights of the published student (batch normalization folded) |
| `data/haller-2-detector-ranges.npz` | its activation ranges, one per output channel of each layer |
| `data/train-student.log` | training log of the published student |
| `data/SHA256SUMS` | SHA-256 of the files of `data/` |
| `../../haller/train_detector.py`, `ensemble_targets.py`, `detector.py`, `height_factor.py`, `detector_export.py` | training, ensemble maps, quantization, height factor, export |

## Requirements

- Python 3.12, numpy 2.5.5, Pillow 13.0.0, scipy 1.18.1,
  opencv-python-headless (page generation; Pillow decides how text is drawn,
  another version changes the pages).
- Python 3.14 with numpy 2.5.5 and Pillow 13.0.0 for the real handwritten words
  (`haller.realwords`).
- PyTorch 2.15 with CUDA for steps 3-5 (`requirements-lock.txt` of this
  repository). The reference run used one NVIDIA GPU with 12 GB.
- poppler-utils 25.03 (`pdftoppm`, `pdfimages`) and, for one template,
  Google Chrome with playwright (`fetch_card_templates.py`).
- Disk: about 20 GB for the shards, 80 GB for the ensemble maps.
- Host memory: 6 GB for each training (step 5 with `--prefetch 1`).
- Time, on an RTX 3060: one training epoch takes 12 to 13 minutes, the whole
  training (steps 3-5) about 30 hours. A shard of pages composed on photos
  takes about 40 minutes of one CPU thread.

Every download goes through `haller/sources.py`: give `--mirror DIR` (or set
`HALLER_SOURCES_MIRROR`) to read the files from a local copy laid out as
`DIR/<source>/<version>/<file>`; a file is used only if its SHA-256 matches,
and `--offline` forbids any download.

## Step 1: external inputs

None of these files is redistributed here; each one comes from its official
source.

```bash
export R=$PWD/work; mkdir -p $R
# handwriting fonts (287 files, data/fonts.sha256)
python -m haller.fonts $R/fonts
# EMNIST (download and check: main README, "Inputs"), then its digits and capitals
python -m haller.emnist $R/EMNIST.npz gzip
python -c "import numpy as np; d = np.load('$R/EMNIST.npz'); k = d['y'] < 36
np.savez('$R/emnist_train.npz', x=d['x'][k], y=d['y'][k])"
# system fonts of the printed text
python recipes/haller-2-detector/fetch_print_fonts.py $R/print_fonts
# printed card templates (25 PNG) and our annotations of them
mkdir -p $R/templates && cp recipes/haller-2-detector/data/card_templates/*.json $R/templates/
python recipes/haller-2-detector/fetch_card_templates.py $R/templates/png
# GNHK (CC BY 4.0): download the train split as described in the main README
# ("Inputs"), check it with data/gnhk.sha256, then cut 6 windows per page with seed 11
python -m haller.detector_gnhk $R/gnhk_train.npz GNHK/train 6 11
```

Two templates (`rapidtoolset_18w_grid`, `rapidtoolset_24w_list`) are exports
of an online generator that has no downloadable file; the script gives their
SHA-256 and explains how they were made.

**Photos of blank paper and cards.** The archive `haller-2-detector-inputs`
of the release (MIT, except the third-party designs printed on the cards)
holds 144 photos of blank paper and notebooks and 233 card variants, their
annotations and masks, and `order.txt` (the order in which the compositor
reads them). Its manifest is `data/photo_inputs.sha256`.

**Word bank of real handwriting.** 25 % of the simulated pages are written
with words cut from real handwriting: 2,562 hands, 57,667 words, from
Openverse photos (CC0, CC BY, public domain), the CSAFE Handwriting Database,
ScaDS German handwriting, BAnQ, Wielkopolska and CREMMA. The word strips come
from the real-handwriting step of the Haller-2 reader recipe: the hands left
out of training in the reader recipe are left out here too.
`generator/word_bank.py` turns the strips into the bank:

```bash
for lot in web-confident csafe scads-german banq wielkopolska cremma; do
  python -m haller.realwords build $lot recipes/haller-2-reader/real-words/$lot.jsonl.gz $R/sources $R/strips/$lot.npz
done
(cd recipes/haller-2-detector/generator && python word_bank.py $R/strips $R/word_bank)
```

The bank has 2,562 hands and 57,667 words; its `index.json` has the SHA-256
`311b960cea0a5cec64e8bb14b963e006d422002408bcc8abb4fdac93e7ba0bda`.

## Step 2: training pages

`make_shards.sh` writes one shard per seed (1,000 pages before the variety
filter): `x` (pages 288 × 384, grey), `y` and `yc` (targets at 144 × 192),
plus the variety log, the audit and the per-page metadata.

The *variety log* records, for every page, the factors that were drawn (word
height, slant, ink, support, layout, number of columns…). The *audit*
compares the statistics of a whole shard with plausible ranges measured on
real photos (`generator/variety/registry.json`): word height, share of pages
with a card, number of columns, and so on. A shard can raise an alert
(statistic outside its expected share) or fail. The *filter* removes the
pages whose factors are outside the ranges where no tolerance is allowed,
before the shard is written.

```bash
export HALLER_FONTS=$R/fonts HALLER_EMNIST=$R/emnist_train.npz \
       HALLER_PRINT_FONTS=$R/print_fonts HALLER_CARD_TEMPLATES=$R/templates \
       PAGES_WORD_BANK=$R/word_bank PHOTO_INPUTS=$PWD/haller-2-detector-inputs OUT=$R/shards
G=recipes/haller-2-detector/make_shards.sh
# first argument: number of shards generated in parallel (one CPU thread each)
bash $G 16 sim-general:0:149 sim-validation:0:0 sim-cards:0:33 sim-layouts:0:69
bash $G 16 photo-supports:0:11 photo-cards:0:8 letter-boxes:5:9
```

`TYPE:FIRST:LAST` generates shards FIRST to LAST of a family; shard i uses
the seed of its family plus i. The letter-boxes shards of the published run
are numbers 5 to 9 (earlier shards of that family were superseded).

| Family | Shards | Pages | Share | Content |
|---|---:|---:|---:|---|
| `sim-general` | 147 of 150 | 140,496 | 50.8 % | simulated lists and cards of every kind: printed card templates, SeedSigner cards, papers, inks, real and synthetic hands, fingerprint and WCC lines, titles, crossed-out words |
| `sim-layouts` | 70 | 67,643 | 24.5 % | the same with hard layouts: rows without numbers, tight columns, tight line spacing, close-ups, spaced capitals next to the fingerprint or the WCC |
| `sim-cards` | 34 | 29,892 | 10.8 % | the same with a card on 99 % of the pages |
| `photo-supports` | 12 | 12,000 | 4.3 % | simulated handwriting composed on photos of blank paper and notebooks |
| `photo-cards` | 9 | 9,000 | 3.3 % | simulated handwriting composed on photos of blank printed cards |
| `letter-boxes` | 5 | 5,000 | 1.8 % | capitals written one per box or widely spaced, with isolated letters of real hands |
| GNHK windows | 1, read 4 times | 12,356 | 4.5 % | portrait windows of the GNHK pages |
| `sim-validation` | 1 | 940 | – | validation, quantization ranges and height factor |

Notes:

- `sim-general6`, `sim-general7` and `sim-general49` fail their audit (word
  height, share of cards) and are left out. Nine `sim-layouts` shards (4, 10,
  28, 29, 31, 41, 46, 49, 53) raise the alert `columns` (7.6-8.9 % of pages
  with six columns, 6 % expected) and are kept.
- Pillow places text glyphs with one of two layout engines, basic or raqm.
  `sim-cards` was generated with raqm, every other family with the basic
  layout; `make_shards.sh` sets `HALLER_TEXT_LAYOUT` for each family. A Pillow
  without libraqm cannot reproduce `sim-cards`. (The generators of the
  Haller-2 reader recipe do not use the same setting: follow each recipe.)
- `letter-boxes` reads the isolated letters of the training hands, the
  templates with letter boxes and the digits of NIST SD19 (variables
  `LETTER_BOXES_*` of `make_shards.sh`).

**Check.** With the same inputs and versions, the generator gives the
published shards bit for bit: on the first 20 pages of one shard of each
family (the pages checked), every page that the variety filter keeps is
identical (`x`, `y`, `yc`), and so is the variety log.

## Step 3: teacher ensemble (six detectors from scratch)

All training commands read the shards in this order (the order of the list
sets the order of the epochs):

```bash
S=$R/shards
SHARDS="$(for i in $(seq 0 149); do case $i in 6|7|49) ;; *) echo $S/sim-general$i.npz;; esac; done)
 $(seq -f "$S/sim-layouts%g.npz" 0 69) $(seq -f "$S/sim-cards%g.npz" 0 33)
 $(seq -f "$S/photo-supports%g.npz" 0 11) $(seq -f "$S/photo-cards%g.npz" 0 8)
 $(seq -f "$S/letter-boxes%g.npz" 5 9) $R/gnhk_train.npz $R/gnhk_train.npz $R/gnhk_train.npz $R/gnhk_train.npz"
OPTS="--shards-in-memory 1 --fast --val $S/sim-validation0.npz --channels reassigned --ema 0.999 \
  --class-weights code=15,crossed=8,fingerprint=5,outside=3 --word-neg 3 --arch wide"
for seed in 1 2 3 4 5 6; do
  python -m haller.train_detector $R/teacher$seed.npz $SHARDS --epochs 20 --seed $seed $OPTS
done
```

- Network `wide`: the U-Net of the Haller-1 detector with every width
  multiplied by about √2 (multiples of 4): 452,731 parameters, input 288 × 384,
  11 output maps at 144 × 192.
- `--channels reassigned`: maps 0 word of the seed, 1 number, 2 card area,
  3 fingerprint line, 4 WCC line, 5 text outside the list, 6 crossed-out
  word, 7 height, 8 card kernel, 9 number-word link, 10 cut word.
- AdamW (weight decay 1e-4), one-cycle schedule with a peak of 3e-3, batch 24,
  bf16 autocast, exponential moving average of the weights (0.999), which is
  what is exported (batch normalization folded).

## Step 4: ensemble maps

```bash
python -m haller.ensemble_targets $R/teach $(echo $SHARDS | tr ' ' '\n' | sort -u) \
  --members $R/teacher1.npz $R/teacher2.npz $R/teacher3.npz $R/teacher4.npz $R/teacher5.npz $R/teacher6.npz
```

The ensemble averages the probabilities of the six members (and their height
maps), page by page, on the pages as stored. The maps take about 80 GB
(uint8, uncompressed).

## Step 5: student

```bash
python -m haller.train_detector $R/student.npz $SHARDS --epochs 8 --seed 3 $OPTS \
  --teacher-maps $R/teach --ens-weight 3 --lr 3e-4 --init $R/teacher2.npz --freeze-bn --prefetch 1
```

The student starts from teacher 2, keeps its batch normalization statistics,
and learns each output from the ground truth and from the ensemble maps with
weights 1 and 3 (card area and card kernel: ground truth only). The published
detector took teacher 2 as starting point and seed 3 for the student, both
chosen on private benchmarks of real photos; the recipe fixes them.
`--prefetch 1` decompresses one shard ahead instead of two: with the ensemble
maps, a shard takes up to 2.5 GB of host memory, and the student then trains
within 6 GB. It does not change the result.

## Step 6: quantization

```bash
python -m haller.detector $R/student.npz $S/sim-validation0.npz $R/student_q.npz --per-channel --count 400
```

int16 weights, int32 biases and multipliers, one activation range per output
channel (99.99th percentile over the first 400 validation pages). The ranges
are computed by PyTorch on the CPU, and the result depends on its vector
instructions: the published ranges were computed with AVX2. To rebuild the
published weights:

```bash
python -m haller.detector recipes/haller-2-detector/data/haller-2-detector-float.npz $S/sim-validation0.npz \
  $R/published_q.npz --per-channel --ranges recipes/haller-2-detector/data/haller-2-detector-ranges.npz
```

(or compute the ranges again with `ONEDNN_MAX_CPU_ISA=AVX2` and
`NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL"` set: same file).

## Step 7: height calibration factor

```bash
python -m haller.height_factor $R/student_q.npz $S/sim-validation0.npz --json $R/height_factor.json
```

The engine sizes the word crops from the height map. Its thresholds were set
with an earlier detector; this tool returns the factor that brings the new
detector to that detector's ratio (0.014908). The ratio is measured with the
integer computation of the engine, on the validation pages: median over pages
of the median of the height map divided by its target. The published detector
measures r = 0.015585, factor **0.957**; the engine applies it from the field
`detector_height_factor` of its weights manifest.

## Step 8: export

```bash
python -m haller.detector_export $R/student_q.npz $R/export --name haller-2-detector --weights-only
```

The weights file (`haller-2-detector.npz`) holds the arrays read by the C
library. Exported from the published quantized model, it has the SHA-256
`327a33b8a1323bc70648c75752c55de6ef664c163f90188332b25a37e868f01e`. The
SeedSigner fork packs it with the reader into `haller-2.bin`
(`python -m seedsigner.helpers.haller.bench pack`), and its manifest
`haller-weights.json` gives the channel layout and the height factor.
Without `--weights-only`, the tool also writes reference vectors and checks
the C maps against the numpy reference; this needs SeedSigner's handwriting C
library of the Haller-1 release (`seedsigner.helpers.handwriting` on the
Python path). For Haller-2, the SeedSigner fork checks the packed weights with
its own tests.

## Reproducibility

| Step | Reproduced | How it is checked |
|---|---|---|
| Downloads | exactly | SHA-256 of every file |
| Pages | exactly, with the same inputs and versions | content of `x`, `y`, `yc`; variety log |
| Training, ensemble maps | not the same bits | bf16 arithmetic and non-deterministic GPU kernels |
| Quantization, height factor, export | exactly | published float model → published weights, byte for byte |

What to expect from a rebuild: on the simulated validation pages, the six
teachers of the published run reach word precision 0.842-0.894 and recall
0.900-0.916, fingerprint F1 0.46-0.59, WCC F1 0.19-0.28; three students
from the same recipe reach word precision 0.888-0.893 and recall 0.904-0.906.
The published student: word 0.8894 / 0.9042, number 0.9055 / 0.9075,
fingerprint F1 0.6033, WCC F1 0.2753, outside text F1 0.6789,
crossed-out F1 0.7398.

A rebuild from scratch with this recipe (one RTX 3060, without the
unpublished photos) gave teachers with word precision 0.867-0.891 and recall
0.897-0.905; one of them had a weak WCC channel (F1 0.07); all six were kept,
since the original run keeps every teacher without selection. Its student reached word 0.8886 / 0.9036,
fingerprint F1 0.583, WCC F1 0.265, and a height factor of 1.087. With the
published reader and engine, it read the exact seed on 1,357 of 1,963 pages
against 1,418 for the published detector, with no wrong verified result
(`releases/haller-2/EVALUATION.md` § 9). The three students of the original
run read 1,356 to 1,418 of these pages exactly; expect a rebuild in that
range, with weights that differ from the published ones.

The student training reads the ensemble maps (about 80 GB) once per epoch,
about 27 minutes per epoch on an RTX 3060 reading from a hard disk. If the
disk is shared, keep these maps out of the file cache (for instance a ZFS
dataset with `primarycache=metadata`) so that they do not evict the cached
data of other programs.

## Licenses

Code: MIT. Photos of blank paper and cards and their annotations
(`haller-2-detector-inputs`): MIT; the designs printed on the cards belong to
their makers. Weights and logs in `data/`: MIT. Downloaded inputs keep their
own licenses: GNHK CC BY 4.0, EMNIST (NIST special database, public domain),
fonts (SIL OFL, Bitstream Vera, GPL with font exception), real handwriting
(licenses listed per source by the reader recipe), card templates (listed in
`data/card_templates.json`; most have no license that
allows redistribution, which is why they are downloaded, never shipped).
