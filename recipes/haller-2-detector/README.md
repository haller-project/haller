# Haller-2 detector: recipe from scratch to the int16 weights

**To use Haller, you do not need to train anything:** download the published
weights (release `haller-2`). This recipe is for checking the work and for
extending it.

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
5. train one *student* detector with random seed 3, the seed of the
   published student (the same seed does not give back its weights: see
   [What to expect](#what-to-expect)), from one member of the ensemble, on the ground truth and on the ensemble
   maps;
6. quantize the student per channel to int16;
7. measure its height calibration factor;
8. export its weights;
9. read a public bench of simulated pages with the student and compare it
   with the published detector.

**Optional full path.** The published student is the best of three students
(seeds 1, 2 and 3). To apply the same selection, train the three students
in step 5, run steps 6 to 8 for each of them, and let the bench of step 9
keep the best one. Step 5 gives the optional command after the default one;
steps 6 to 9 loop over `$SEEDS` (`3` by default, `"1 2 3"` on the optional
path).

### What to expect

Neither path gives back the published student, for two reasons:

- **The public data differ.** The training part of the pages composed on
  photos used 108 photos of blank paper and notebooks and 156 card variants.
  15 of these photos and 16 of these variants show printed matter of third
  parties (an advertisement, a book cover, a product label) and are not
  published. The published archive holds 144 photos and 233 variants: the
  training part listed in `data/photo_*_train.txt` (93 and 140), and the
  photos kept for measurements, which never enter training. Shards made from
  the published inputs differ from the original ones for these two families
  (about 8 % of the pages).
- **Training is not bit-reproducible.** The training script enables cuDNN
  benchmark mode and bf16 autocast and does not request deterministic
  algorithms, so identical weights are not guaranteed, even on the same
  machine. One observation only: a run restarted from scratch on the same GPU
  model with the same software versions (driver, CUDA, PyTorch) gave the same
  validation figures for its first four epochs; full bit-identity was not
  checked. On another GPU model or with other library versions, the GPU
  kernels change the order and the precision of the floating-point
  operations; the rounding differences are tiny at first and grow over the
  epochs. The published student was trained on another machine and with data
  that are not all published (see above), so a rebuild gets weights of a
  close level, not the same bits.

Expected result of the default path, on the selection bench of step 9:
about the range of the three students of the original run (1,938 to 2,013
exact seeds of 2,860 pages), with no wrong verified result. A rebuild of the
seed-3 student with this recipe read 1,961. This is not necessarily the
level of the published student (2,013). The optional full path trains three
students and keeps the best one, which is how the published student was
chosen; it applies the same selection method, which may come closer to the
published level, but it does not give back the published weights.

Every step other than training is deterministic: downloads and weights are
checked by SHA-256, the pages of the selection bench by one digest per plan.
The float weights of the published student and its activation ranges are in
`data/`: from them, the second command of step 6, then the commands of
steps 7 and 8 with `$R/published_q.npz` in place of `$R/student${seed}_q.npz`,
rebuild the published weights byte for byte.

## Contents

| Path | Role |
|---|---|
| `generator/` | page generators, variety log, audit and filter (Python, CPU) |
| `make_shards.sh` | generates shards of 1,000 pages, audits and filters them |
| `selection/` | selection bench of step 9: page generator, reading by the published engine, list of its fonts |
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
  repository). Each training fits in 6 GB of GPU memory.
- poppler-utils 25.03 (`pdftoppm`, `pdfimages`) and, for one template,
  Google Chrome with playwright (`fetch_card_templates.py`).
- For the selection bench (step 9): pymupdf 2.2 and embit, git, jq, and a C
  compiler with make for the engine of the SeedSigner fork.
- Disk: about 20 GB for the shards, 80 GB for the ensemble maps, 0.4 GB for
  the pages of the selection bench.
- Host memory: 6 GB for each training (step 5 with `--prefetch 1`).
- Amount of work: 281 shards of 1,000 pages, each generated by one CPU
  thread; six teachers of 20 epochs and one student of 8 epochs, about
  276,000 pages per epoch (128 epochs in all; 144 with the three students of
  the optional path); one pass of the six teachers over the training pages
  for the ensemble maps; 2,860 bench pages, generated once, then read on the
  CPU by the student (or the three students) and by the published reference.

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

## Step 5: the student

```bash
OPTS_STUDENT="--epochs 8 --teacher-maps $R/teach --ens-weight 3 --lr 3e-4 --init $R/teacher2.npz --freeze-bn --prefetch 1"
python -m haller.train_detector $R/student3.npz $SHARDS --seed 3 $OPTS $OPTS_STUDENT
```

The student starts from teacher 2, keeps its batch normalization statistics,
and learns each output from the ground truth and from the ensemble maps with
weights 1 and 3 (card area and card kernel: ground truth only). Teacher 2 as
starting point was chosen on private benchmarks of real photos; the recipe
fixes it. `--prefetch 1` decompresses one shard ahead instead of two: with
the ensemble maps, a shard takes up to 2.5 GB of host memory, and the student
then trains within 6 GB. It does not change the result.

**Optional: three students.** Train seeds 1 and 2 as well. The three
students differ only by their seed (order of the shards, augmentation).

```bash
for seed in 1 2; do
  python -m haller.train_detector $R/student$seed.npz $SHARDS --seed $seed $OPTS $OPTS_STUDENT
done
```

Steps 6 to 9 below use `SEEDS=3`; on the optional path, set `SEEDS="1 2 3"`.

## Step 6: quantization

```bash
SEEDS=${SEEDS:-3} # optional path: SEEDS="1 2 3"
for seed in $SEEDS; do
  python -m haller.detector $R/student$seed.npz $S/sim-validation0.npz $R/student${seed}_q.npz --per-channel --count 400
done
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
SEEDS=${SEEDS:-3}
for seed in $SEEDS; do
  python -m haller.height_factor $R/student${seed}_q.npz $S/sim-validation0.npz --json $R/height_factor$seed.json
done
```

The engine sizes the word crops from the height map. Its thresholds were set
with an earlier detector; this tool returns the factor that brings the new
detector to that detector's ratio (0.014908). The ratio is measured with the
integer computation of the engine, on the validation pages: median over pages
of the median of the height map divided by its target. The published detector
measures r = 0.015585, factor **0.957**; the engine applies it from the field
`detector_height_factor` of its weights manifest. Each student has its own
factor: the three students of the original run measure 0.892 (seed 1), 0.898
(seed 2) and 0.957 (seed 3); the seed-3 rebuild measured 1.087.

## Step 8: export

```bash
SEEDS=${SEEDS:-3}
for seed in $SEEDS; do
  python -m haller.detector_export $R/student${seed}_q.npz $R/export$seed --name haller-2-detector --weights-only
done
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

## Step 9: selection bench

The student reads a public bench of simulated pages with the published
engine, next to the published detector. On the optional path, the three
students read the same pages and the bench keeps one: the one with the most
exact seeds among those with no wrong verified result. The bench uses
simulated pages only, generated from public sources with fixed seeds:
`selection/pages.py` writes 5 plans of 572 pages (seeds 101 to 105, 2,860
pages): seeds written by hand on plain, lined or squared paper, on
SeedSigner's backup card or on the Haller printable card, in capitals
(EMNIST test letters), lowercase or cursive (49 handwriting fonts; 14 of
them are also among the 287 training fonts), with or without the
fingerprint and the WCC, and about one page in five with a deliberate error
(wrong, missing, misspelled or swapped word, invalid checksum, wrong
fingerprint or WCC). `selection/read.py` puts each student into the published
weights blob in place of the published detector, with its own height factor;
the reader and the engine stay those of the release.

```bash
SEEDS=${SEEDS:-3}
git clone https://github.com/haller-project/seedsigner-haller $R/seedsigner
sha256sum $R/seedsigner/src/seedsigner/resources/haller/haller-2.bin   # a073ef30…, the Haller-2 release
make -C $R/seedsigner/src/seedsigner/helpers/haller/native tools
export HALLER_SEEDSIGNER=$R/seedsigner
python -m haller.emnist $R/emnist_test.npz --download $R/emnist --split test
python -m haller.fonts $R/selection_fonts --list recipes/haller-2-detector/selection/fonts.sha256
B=recipes/haller-2-detector/selection
for s in 101 102 103 104 105; do
  python $B/pages.py generate $R/selection/plan$s --seed $s --emnist $R/emnist_test.npz --fonts $R/selection_fonts
  python $B/pages.py digest $R/selection/plan$s --seed $s
done
python $B/read.py $R/selection/res --pages $R/selection/plan10{1,2,3,4,5} --detector published \
  $(for seed in $SEEDS; do
      echo --detector seed$seed=$R/export$seed/haller-2-detector.npz:$(jq .factor $R/height_factor$seed.json)
    done)
```

`pages.py generate` can run in slices (`--start`, `--end`) in parallel: each
page depends only on the seed of its plan and its number. With numpy 2.5.5,
Pillow 13.0.0, scipy 1.18.1 and pymupdf 2.2, the digests of the 5 plans are:

```
7973b9e5238df48c08a7166a67363db0aa71fba6699ef8531ff182877215d829  seed 101
ddb2edc774acafc02a78392a8e6dc6107992fe3e229ffee569802b3b354be9ef  seed 102
20edab45223e8d645fdf46cd676b4817d4f12d06995ac282365b161a9b9ca927  seed 103
d90bfea8101013e508b8c1514a4b615cf1e0dc9bccb022639ef44997efe04a1b  seed 104
3292cb08ef67d280ac3eeb7f2db4091bfeab2f1255d0be8b4bc1fe065f50ab05  seed 105
```

`read.py` writes `summary.md` and names the student kept: the one with the
most exact seeds among those with no wrong verified result. On the default
path there is one candidate, so `read.py` simply marks it as kept.
`published` reads the release as it is, for reference; it is never a
candidate. In `summary.md`, the last column compares each detector with the
kept one; on the default path it appears on the `published` row, with
gained and lost swapped relative to the table below.

The engine is the one whose weights blob has the SHA-256
`a073ef30ea0abab6ac7ddbe33631238f409d203fbd1790a809cd2fb6a9d08b17` (the
Haller-2 release); another engine gives other numbers. Reference results on
this bench (2,860 pages, 51,480 words written): the three students of the
original run, and the seed-3 student rebuilt with this recipe. The
`published` row is left out: it reads the same blob as the original seed 3
and gives the same results.

| Student | Height factor | Exact seeds | Words read correctly | Verified | Wrong verified | Against the published student (gained / lost) |
|---|---:|---:|---:|---:|---:|---|
| original seed 1 | 0.892 | 1,938 | 41,281 | 1,018 | 0 | +89 / −164 (p = 2.8e-6) |
| original seed 2 | 0.898 | 1,978 | 42,210 | 1,035 | 0 | +96 / −131 (p = 0.024) |
| **original seed 3 (published)** | 0.957 | **2,013** | 42,153 | 1,052 | 0 | – |
| rebuilt seed 3 (default path) | 1.087 | 1,961 | 41,984 | 996 | 0 | +119 / −171 (p = 0.0027) |

(p: exact McNemar test on the pages read exactly by one student and not the
other.) **Expected result of the default path:** about 1,938 to 2,013 exact
seeds and 0 wrong verified. Run on the three students of the original run,
the bench keeps seed 3, the student that was published. On a rebuild with
the optional path, it keeps the best of your three students. For that student, the blob that `read.py`
builds is byte for byte the blob of the release. The weights of the original
seed-1 and seed-2 students are not published: of the original rows, only the
seed-3 row can be reproduced from `data/` (steps 6 to 8). The three original
students rank in the same order on the full reading of 1,963 pages of
`releases/haller-2/EVALUATION.md` § 9, which includes private photos (seed 3:
1,418 exact seeds, seed 2: 1,403, seed 1: 1,356). The validation scores
logged by the training do not rank them: word F1 0.8966 (seed 1), 0.8972
(seed 2) and 0.8967 (seed 3), and seed 1 has the best fingerprint and WCC F1
(0.605 and 0.284, against 0.603 and 0.275 for seed 3).

## Reproducibility

| Step | Reproduced | How it is checked |
|---|---|---|
| Downloads | exactly | SHA-256 of every file |
| Pages | exactly, with the same inputs and versions | content of `x`, `y`, `yc`; variety log |
| Training, ensemble maps | not bit-identical; first epochs matched once on the same GPU and software | cuDNN benchmark mode and bf16 autocast; other GPU kernels change the order and precision of floating-point operations; the differences grow over the epochs |
| Quantization, height factor, export | exactly | published float model → published weights, byte for byte |
| Selection bench pages | exactly, with the same versions | digest of each plan (step 9) |

What to expect from a rebuild: on the simulated validation pages, the six
teachers of the published run reach word precision 0.842-0.894 and recall
0.900-0.916, fingerprint F1 0.46-0.59, WCC F1 0.19-0.28; the three students
of the original run reach word precision 0.888-0.893 and recall 0.904-0.906.
The published student: word 0.8894 / 0.9042, number 0.9055 / 0.9075,
fingerprint F1 0.6033, WCC F1 0.2753, outside text F1 0.6789,
crossed-out F1 0.7398.

A rebuild from scratch with the default path of this recipe (without the
unpublished photos, one student: seed 3) gave teachers with word precision 0.867-0.891 and
recall 0.897-0.905; one of them had a weak WCC channel (F1 0.07); all six
were kept, since the original run kept every teacher without selection. Its
student reached word 0.8886 / 0.9036, fingerprint F1 0.583, WCC F1 0.265,
and a height factor of 1.087. With the
published reader and engine, it read the exact seed on 1,357 of 1,963 pages
against 1,418 for the published detector, with no wrong verified result
(`releases/haller-2/EVALUATION.md` § 9). The three students of the original
run read 1,356 to 1,418 of these pages exactly. On the selection bench of
step 9, the rebuilt student reads 1,961 of 2,860 pages exactly, within the
range of the three original students (1,938 to 2,013). Expect a rebuild in
these ranges, with weights that differ from the published ones. The original
run trained three students and kept one, chosen on private photos; the
optional path of step 9 makes this choice with public pages; run on the
three original students, it keeps the same one.

The student training reads the ensemble maps (about 80 GB) once per epoch.
On a hard disk, this reading, not the GPU, sets the pace of the training. If
the disk is shared, keep these maps out of the file cache (for instance a ZFS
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
