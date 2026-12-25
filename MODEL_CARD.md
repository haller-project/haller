# Model card: Haller-2.1

Haller reads BIP39 seed words written by hand, from a still taken by the
camera of a signing device. Haller-2 is its second model generation, with two
small networks, a word detector and a multitask reader. Haller-2.1 keeps the
detector of Haller-2 and fine-tunes its reader on words stamped into metal
plates (see [What changes in Haller-2.1](#what-changes-in-haller-21)). A C engine in the
SeedSigner fork [`seedsigner-haller`](https://github.com/haller-project/seedsigner-haller/tree/handwritten-seed)
runs them offline, in 16-bit integers, then checks the result with the BIP39
checksum, the master key fingerprint and the Word Check Code. The same C
engine also runs on an ESP32-P4 board.

Two optional lines can be written next to the words; both are recommended,
neither is required:

- the **master key fingerprint** (BIP32, 8 hexadecimal digits) of the words
  alone, as SeedSigner shows it;
- the **Word Check Code (WCC)**: 6 capital letters that the fork computes
  from the words (two Reed-Solomon parity symbols of the word indices,
  [specification](https://hallerseed.org/spec.html)).

| | |
|---|---|
| Version | `haller-2.1` (git tag of this repository) |
| Weights | detector frozen on 2026-12-03 (unchanged since `haller-2`); reader fine-tuned on 2026-12-19 |
| Status | proof of concept; not proposed upstream to SeedSigner |
| License of the weights | MIT, with the notices of [`NOTICE.md`](NOTICE.md) |
| Recipes | [`recipes/haller-2-reader-metal`](recipes/haller-2-reader-metal/README.md) (reader of Haller-2.1), [`recipes/haller-2-reader`](recipes/haller-2-reader/README.md), [`recipes/haller-2-detector`](recipes/haller-2-detector/README.md) |
| Evaluation reports | [`releases/haller-2.1/EVALUATION.md`](releases/haller-2.1/EVALUATION.md) (what changes in Haller-2.1), [`releases/haller-2/EVALUATION.md`](releases/haller-2/EVALUATION.md) (Haller-2 against Haller-1) |
| Previous versions | Haller-2, tag `haller-2`; Haller-1, [`releases/haller-1/MODEL_CARD.md`](releases/haller-1/MODEL_CARD.md) |
| Contact | issues of this repository |

## What changes in Haller-2.1

Haller-2.1 changes the reader only. It is the Haller-2 reader fine-tuned once
more (2 epochs of 1.2 million strips) with 15 % of its strips replaced by
words stamped into metal plates, cut from synthetic photos of stamped seed
plates ([`recipes/metal-plates`](recipes/metal-plates/README.md),
[`recipes/haller-2-reader-metal`](recipes/haller-2-reader-metal/README.md)).
The detector, the engine, the network sizes and the int16 format are those of
Haller-2, so the reading time is expected to stay the same (not measured on
a device). Full report:
[`releases/haller-2.1/EVALUATION.md`](releases/haller-2.1/EVALUATION.md).

| Measure (same engine, paired) | Haller-2 | Haller-2.1 |
|---|---:|---:|
| Real stamped plates (web photos, 13 sources): seed words read alone, cut at their known position | 48.1 % | **57.1 %** |
| Real stamped plates (web photos, 17 sources), whole plate: words found and read | 28.9 % | **35.3 %** |
| Real stamped plates used while developing the renderer (web photos, 5 sources): seed words read alone | 60.0 % | 60.0 % |
| Plates mostly engraved or made of letter tiles (web photos, 10 sources): seed words read alone | 78.6 % | 80.8 % |
| Paper, 1,962 pages: exact seeds | 1,417 | 1,418 |
| Paper, 98 test photos: exact seeds | 64 | 62 |
| Paper, 98 test photos: words read right | 1,184 | 1,170 |
| Real handwritten words read alone (1,872 words of tuning and development photos), weighted by writing style | 93.49 % | 93.94 % |
| Paper, 1,962 pages: wrong verified | 0 | **0** |

On stamped plates, Haller-2.1 reads about 9 more seed words in 100 (95 %
interval +2.5 to +17.5 points); on engraved plates and letter tiles, which
the renderer does not model, it changes little. No version read a whole
metal seed exactly in the 2 web photos that show one. On paper, the
difference is within the noise of a fine-tuning: on the 98 test photos, 3
seeds lost and 1 gained (difference −2 exact seeds, 95 % interval −6 to +2,
exact McNemar test p = 0.62), all four shown as uncertain by both versions;
two control fine-tunings without metal images read 63 and 60 exact seeds of
the 98 test photos. No writing style loses more than 1 %. On the regression
set of the fork, 2 of 96 cases turn from verified to not verified (the
words are flagged; no wrong verified result). On an ESP32-P4 board, the
haller-2.1 weights read 16 demonstration pages with the same status and the
same number of words as on a PC, in 5.2 s per page on average. They have not
yet run on a Raspberry Pi Zero: the reading time there is expected from the
unchanged engine, not measured. The
metal measurements rest on few photos from the web, not on scans by a
signing device: they show a direction, not the rate a user should expect.

Unless a number is labelled Haller-2.1, the measurements below are those of
Haller-2, made with the Haller-2 reader.

## Components

| File | Role | SHA-256 |
|---|---|---|
| `haller-2-detector.npz` | word detector | `327a33b8a1323bc70648c75752c55de6ef664c163f90188332b25a37e868f01e` |
| `haller-2-reader.npz` | multitask reader (Haller-2.1) | `1ad36b91d247bc4677e9a94ccbb87ebd0c811e114f1154a8aa87903106f5924d` |
| `haller-2.bin` | both networks packed into the one file read by the engine | `6e2a7f0e70fdaac5cdd4320dc10545e65afa1dd19acb7f5606beaf7ff3e7c161` |

The files of a `haller-2.M` release have the names and the format of the
Haller-2 files. The fork checks the SHA-256 of `haller-2.bin` against its manifest
`haller-weights.json` each time it loads it: use a fork commit whose
manifest names `haller-2.1`, or replace the blob and the manifest together. The detector file is the Haller-2
detector, byte for byte.

**Word detector** (`haller-2-detector.npz`, 917,746 bytes).

- Input: the still reduced to 288 × 384 pixels, grayscale.
- Network: a U-Net of 3 × 3 convolutions, 452,731 parameters. It has the
  layout of the Haller-1 detector, with every width multiplied by about √2.
- Output: 11 maps at 144 × 192: seed words, line numbers, card area,
  fingerprint line, Word Check Code line, text that is not part of the seed,
  crossed-out words, word height, card kernel, links between a number and
  its word, words cut by the frame.
- The engine scales the height map by a calibration factor of 0.957, given
  in the weights manifest of the fork.

**Multitask reader** (`haller-2-reader.npz`, 737,924 bytes).

- Input: one line of the page, normalized to an ink map 32 pixels high.
- Network: four convolutional blocks (24, 48, 96 and again 96 channels) and two 1-D
  convolutions of 192 channels, the second one dilated; 364,814 parameters.
- Output: CTC over 38 classes (blank, `a-z`, `0-9`, space).
- One network reads the BIP39 words (alone or after their line number), the
  fingerprint and the WCC. It replaces the three readers of Haller-1.

Parameters count the integer weights and biases of the files (batch
normalization folded). Weights are int16; the engine computes in integers
and gives the same bits on x86 and ARMv6 (Raspberry Pi Zero). On the RISC-V
cores of the ESP32-P4, the vector code of the engine up to fork release
0.8.7-haller.1 could read a stale value: some internal values differed, with
no changed word on the 16 demonstration pages, read repeatedly (no bound for
other pages).

**Engine around the networks** (SeedSigner fork, not part of this release):
it orders the words found by the detector into lines and columns, decodes
each word against the 2,048 English BIP39 words, searches the seed with the
BIP39 checksum, reads the fingerprint and WCC lines, and grades the trust of
the reading, which the fork shows to the user. The numbers below measure the engine with
these weights. A change in the engine changes them.

## Intended use

- Reading a BIP39 seed of 12 to 24 English words written by hand: on an
  official SeedSigner seed card, on another maker's card, or on a list you
  wrote yourself (blank or ruled paper, one or two columns, with or without
  numbers).
- On an offline signing device: the still stays in memory, nothing is sent.
- **Haller saves typing; it never replaces reading your words.** If you wrote
  the fingerprint and it matches, the seed is announced as **verified**; it is
  the only state announced as right. If you also wrote the WCC and it
  matches, the fork lets you skip the word-by-word comparison, which stays
  recommended. In every other case, you compare each word with your paper.

Out of scope: languages other than English BIP39; secrets other than BIP39
seeds; printed text and screenshots; any use where a wrong word could move
funds without a human check.

## Training data

All training data are public or synthetic. No photo taken by a user of the
reader, no photo of a participant and no photo of a test set is used. Sources
and licenses: [`NOTICE.md`](NOTICE.md).

**Reader.** A base reader is trained from scratch on 2.4 million line strips,
then fine-tuned on 1.2 million strips, 12 % of which are Word Check Code
lines (shares in [`recipes/haller-2-reader/mixtures.txt`](recipes/haller-2-reader/mixtures.txt)):

| Data | Share of the base mixture |
|---|---:|
| Synthetic lines and words: handwriting fonts and EMNIST letters, NIST SD19 letters of one writer per word, fonts composed letter by letter; numbered lines, single words, fingerprints | 56.5 % |
| Real handwritten words cut from public photos (Flickr, Wikimedia Commons, EWCCE-DATA), plus a second draw of those written in capitals | 14.8 % |
| GNHK words | 9.1 % |
| Real handwriting datasets: CSAFE, ScaDS.AI German, BAnQ "Copiste d'un jour", Wielkopolska, CREMMA-Wikipedia | 6.8 % |
| Cursive-font words and BIP39 words generated by the Emuru model in the hands of GNHK writers (data of the Haller-1 recipe) | 7.0 % |
| Kaggle "Handwriting Recognition" names | 5.8 % |

The Word Check Code lines of the fine-tuning are written with fonts and
EMNIST letters, NIST SD19 letters, and capital letters isolated from public
photos of real handwriting.

**Reader of Haller-2.1.** The reader above, fine-tuned once more on the same
1.2 million strips with 15 % of them replaced by 22,355 strips of words
stamped into metal plates (each used about 16 times over the 2 epochs): 2,500 synthetic photos
of stamped plates seen by a SeedSigner camera, rendered with Blender from
fixed random seeds, cut as the engine cuts words, strips with an illegible
letter left out ([`recipes/haller-2-reader-metal`](recipes/haller-2-reader-metal/README.md)).
Photos of real plates from the web guided the work on the renderer; every
candidate reader was read on them, and earlier results on them guided the
share of metal strips and the filter. The published reader was chosen on the
paper benchmarks only; no real photo was used for training.

**Detector.** 276,387 pages per epoch. Each shard of 1,000 pages was checked
automatically against expected ranges (word height, share of cards, number of
columns) before training (details in the [detector recipe](recipes/haller-2-detector/README.md#step-2-training-pages)):

| Pages | Share |
|---|---:|
| Simulated lists and cards of every kind (printed card templates, SeedSigner cards, papers, inks, synthetic hands and real words, fingerprint and WCC lines, titles, crossed-out words) | 50.8 % |
| The same with hard layouts (no numbers, tight columns, tight line spacing, close-ups) | 24.5 % |
| The same with a card on almost every page | 10.8 % |
| Simulated handwriting composed on photos of blank paper and notebooks | 4.3 % |
| Simulated handwriting composed on photos of blank printed cards | 3.3 % |
| Capitals written one per box or widely spaced | 1.8 % |
| GNHK pages | 4.5 % |

**Data publication.** The training code, the generators of the training
data, manifests and checksums are published; datasets are not redistributed.
The generators of the evaluation pages are not published (see
[Test set](#test-set)). Each recipe downloads every
source from its official location (pinned version, SHA-256 checked) and
regenerates every synthetic image from seeds. The photos of blank supports
and blank cards taken for Haller are published as a dataset of the release
(`haller-2-detector-inputs`). The published weights also depend on data that
are not published:

- the detector saw 15 photos of blank paper and 16 card variants that show
  third-party printed matter (an advertisement, a book cover, a product
  label); the recipe trains without them;
- a few training choices were made on private photos: the step where the
  learning rate of the base reader starts to decay and the detector chosen as
  the starting point of the student. The recipes fix these values. The
  original run trained three students (seeds 1, 2 and 3) and published the
  one that read best on private photos. The detector recipe trains one
  student (seed 3) by default; its optional full path trains three and makes
  this choice with a public bench of simulated pages. Run on the three
  original students, that bench keeps the published one.

## Evaluation

Full report and every test set: [`releases/haller-2/EVALUATION.md`](releases/haller-2/EVALUATION.md).
Comparison: Haller-1 as published (tag `haller-1`, with the engine of the
fork published with it) against Haller-2, on the same pages.

Definitions (per page):

- **verified**: the fingerprint written with the words is read and matches
  the seed. It is the only state announced as right.
- **wrong verified**: verified, but not the written seed. This is the
  dangerous case.
- **exact**: every word displayed is the written one, whatever the trust
  level.
- **words**: words displayed correctly.

Three kinds of pages:

- **fresh simulated pages**: generated after the weights were frozen, with
  seeds used nowhere else, read once per engine. Their generators are not
  published, so that nobody trains on them. One set composes the pages from
  real handwritten words of 53 writers kept out of training.
- **test-set photos** (90, private): 70 photos of blank cards of other makers
  with simulated writing composited on them, and 20 photos of handwritten
  seeds (18 taken by SeedSigner devices, 2 by phones). Section
  [Test set](#test-set) gives their manifest.
- **tuning photos** (147, private): photos used to choose settings of the
  engine; they are reported apart and never count as a test.

### Results

| Test set | Pages | Haller-1 | Haller-2 |
|---|---:|---:|---:|
| Wrong verified, fresh simulated pages | 13,895 | 0 | **0** |
| Verified, fresh simulated pages | 13,895 | 3,419 | **4,799** |
| Fresh simulated pages, exact, weighted by writing | 9,707 | 65.2 % | **72.8 %** |
| Fresh hard layouts, exact, weighted by writing | 1,926 | 52.1 % | **72.3 %** |
| Fresh pages written with real words of 53 held-out writers, exact | 152 | 129 | **147** |
| 24 words without line numbers, exact | 150 | 11 | **119** |
| Cards with a fingerprint and a WCC, verified | 1,710 | 682 | **1,091** |
| Test-set photos, exact / words | 90 | 52 / 939 | **56 / 1,076** |
| Wrong seeds shown at the high trust level, fresh pages | 11,785 | 17 | **16** |

"Weighted by writing" averages the share of exact seeds over capitals (0.6),
lowercase (0.3) and cursive (0.1), the writing styles in the order Haller
recommends them. On the paired pages, Haller-2 gains 7.7 points on the
simulated pages (95 % interval 7.0 to 8.4) and 20.1 points on the hard layouts
(18.0 to 22.3). On the 90 test-set photos it reads 137 more words (62 to
220); the gain in exact seeds (+4, from −1 to +10) is not significant.

**Wrong verified.** 0 among 4,799 verified fresh pages (95 % upper bound
0.063 %). The engine accepts a fingerprint reading only when its probability,
among all strings of 8 hexadecimal digits, is at least 7e-4; at most 1,428
strings can reach it. The fingerprint of a wrong seed is uniform over 2^32
values, so it matches by chance with a probability of at most
1 / (7e-4 × 2^32) = 3.3e-7, whatever the calibration of the networks. The
engine compares at most 3 seeds with the fingerprint per scan: at most 1e-6
per scan.

**Skipping the comparison.** The fork offers it only on a verified seed
whose WCC also matches. On fresh pages built for it, it was offered on 114 of
400 pages with words, fingerprint and WCC, and on 693 of 1,710 cards. It was
never offered on a wrong seed, nor on a page whose WCC was wrong by one letter
or belonged to another seed. On tuning pages, the WCC of 298,500 wrong seeds
(one or two words changed, valid checksum) never passed on any of the lines
compared (at most 12): 95 % upper bound 1.0e-5. If this is independent of the
fingerprint check, a wrong seed is offered the skip with a probability of the
order of 1e-11 per scan.

### Results by writing

Exact seeds on fresh simulated pages: capitals 74.7 → **78.9 %**, lowercase
53.6 → **68.0 %**, neat cursive 42.4 → **50.8 %** (Haller-1 → Haller-2). On the
90 test-set photos (simulated writing on 70 of them): capitals 30 → 32 of 42,
lowercase 18 → 19 of 33, cursive 4 → 5 of 15.

### Test set

The test-set photos stay private while the set is in use, so that they do not
reach the training data of later models and keep measuring reading on unseen
pages.

| | |
|---|---|
| Manifest | [`releases/haller-2/test-manifest.json`](releases/haller-2/test-manifest.json): SHA-256 of each of the 90 files and the composition of the set by capture (SeedSigner camera, phone, composited), source, writing, support and number of words; no image, no seed |
| SHA-256 of the manifest | `9bf0535f62fe7d0c47f6ed7f39ebb390073ed43016e9a50030f4ee987fd70cd0` |
| Relation to Haller-1 | 76 files are files of the Haller-1 test set; 13 replace cards of that set, turned upright; 1 is a photo sent by a volunteer of the project's handwriting collection after 2026-11-23 |
| Evaluation code | the reading engine of the SeedSigner fork |
| Other models | evaluated on the same set on request (issue of this repository) |

The manifest lists 2 photos of unknown writing; the results by writing count
them with the capitals.

Haller-2.1 is compared with Haller-2 on 98 test photos: the 90 above and 8
photos sent later by volunteers. Manifest
[`releases/haller-2.1/test-manifest.json`](releases/haller-2.1/test-manifest.json),
SHA-256 `5db61e2e19ebd3ac7b48784840ff593b4d09c41df179614c593a30c9f8ae36e0`.

### Speed

| Device | Measure | Haller-1 | Haller-2 |
|---|---|---:|---:|
| Raspberry Pi Zero (ARMv6, one core at 1 GHz) | 17 photos of handwritten seeds, reading alone, total | 251.9 s | **123.1 s** |
| Raspberry Pi Zero | same 17 photos, median per photo | – | **6.1 s** |
| ESP32-P4 (two RISC-V cores at 400 MHz) | 16 demonstration pages, reading in the application, mean per page | – | **5.2 s** |

On the Pi Zero, "reading alone" means the C library without the running
application, which adds about 5 %. Haller-1 was not measured on the ESP32-P4.
Dates and protocol: [evaluation report](releases/haller-2/EVALUATION.md#8-speed).

## Known limitations

- **A valid checksum does not prove a correct reading.** One random wrong
  combination of words in 16 passes the checksum of a 12-word seed (1 in 256
  for 24 words). Only a matching fingerprint makes a seed verified.
- **Confident wrong readings exist.** 16 wrong seeds were shown at the high
  trust level on 11,785 fresh pages. 11 of them are on adversarial pages
  (crossed-out words, look-alike words such as shop and ship); none was
  verified. Compare your words when the seed is not verified.
- **Abbreviated words** (first 4 letters) are read no better than by
  Haller-1: 148 of 400 exact on both (Haller-2; not measured again with
  Haller-2.1, whose only measure on abbreviated words is the metal plate
  below).
- **Orientation.** The page must be upright: slants and perspective are
  followed, a page upside down or turned a quarter turn is not read.
- **False card detection.** The detector can take part of a plain sheet for a
  seed card; its words are then read as another document and every word is
  uncertain.
- **Cursive** is read worst, lowercase less well than capitals.
- **Several documents in the camera view**, three columns or more, blurry
  stills and very small writing often fail.
- **Evaluation coverage.** Only 20 of the 90 test-set photos carry real
  handwriting, from few writers; most measurements use simulated pages.
- **Metal plates.** The gain of Haller-2.1 is measured on stamped plates in
  web photos, from 13 sources for seed words read alone and 17 for whole
  plates; no real plate was scanned by a signing device. These photos were
  used to judge the realism of the renders and were read by every candidate
  reader, and earlier results on them guided the share of metal strips and
  the filter; none was used for training, and the reader was chosen on
  paper. On the plates collected last, mostly engraved or letter tiles, the
  reader gains little (78.6 % → 80.8 %, not significant); on whole plates
  of these kinds, the detector, unchanged, finds few words (15.2 % →
  16.5 %). On the only real plate written with 4-letter abbreviations (1
  source), the reading in the engine's mode for abbreviated words drops from
  98.1 % to 77.8 %. A plate holding many word boxes (about 50) can
  exceed the memory of the engine: the reading stops with an error and shows
  no word. Labels that are not BIP39 words (`SATS`, `KEYS`…) are read as the
  nearest BIP39 word, sometimes with a reader score of 0.95 or more, the
  level at which the review screen shows a word as sure (section 3 of the
  evaluation report): compare every word with the
  plate. A wrong seed is still
  never announced as verified: that requires a matching fingerprint.

## Ethical and security considerations

A seed phrase gives full control of the funds it protects. The reader is meant
for an offline device that keeps the still in memory only. The weights
contain no seed and were trained on no real seed. Test seeds are random,
valid and never used for funds. The WCC and the fingerprint are derived from
the seed: keep them as secret as the words.

## Reproducibility

You do not need to train anything to use Haller: the published weights are
attached to the release. The recipes are for checking the work and for
extending it.

Each network has a recipe that starts from the official sources:
[`recipes/haller-2-reader`](recipes/haller-2-reader/README.md) and
[`recipes/haller-2-detector`](recipes/haller-2-detector/README.md); the
reader of Haller-2.1 adds
[`recipes/haller-2-reader-metal`](recipes/haller-2-reader-metal/README.md)
on top of the first.

- **Reader of Haller-2.1.** Given the training files of the Haller-2 reader
  recipe:
  - the plates and scenes are rebuilt exactly;
  - from the renders used to train the published reader (not distributed),
    the word images are rebuilt bit for bit;
  - the filter and the training files are bit for bit with numpy 2.2.4; with
    the numpy 2.5.5 locked by the recipe, the filter keeps one more word
    image, exactly on the threshold, and one training file differs by it;
  - the renders carry the noise of the GPU path tracer, and the fine-tuning
    is not deterministic.
  Rebuilt with the recipe from new renders: 1,417 exact seeds of 1,962
  pages (published Haller-2.1: 1,418; Haller-2: 1,417), 0 wrong verified;
  seed words of 96 held-out rendered plates 90.2 % (published: 89.8 %).

- **Exact steps.** Downloads (SHA-256), generated data, quantization, height
  factor and export are deterministic. The published float weights
  (`recipes/haller-2-reader/data`, `recipes/haller-2-detector/data`, with the
  activation ranges of the detector) quantize to the published int16 files
  bit for bit.
- **Training** on another machine gives networks close to the published
  ones, not the same bits. The reader's training is not deterministic (cuDNN
  and the CTC loss on CUDA). The detector's training is not deterministic
  either (cuDNN benchmark mode, bf16 autocast); on the same GPU model with the
  same software versions a restarted run matched for its first epochs, which
  is not a guarantee of identical weights. On another GPU model the kernels
  change the order and precision of the floating-point operations, and the
  differences grow over the epochs.
- **Reader, rebuilt from scratch with the recipe**:
  - 1,872 BIP39 words cut from tuning photos, weighted by writing: 93.63 % against 93.49 % for the
    published reader (paired difference +0.14 point, 95 % interval −0.55 to
    +0.85; three training runs of the published reader with different random
    seeds: 93.38 to 93.51 %);
  - full reading of 1,962 pages with the published detector (97 test photos:
    the 89 files shared with the Haller-1 test set and 8 volunteer photos;
    147 tuning photos; 1,718 simulated pages): 1,415 seeds exact against
    1,417, 0 wrong verified on both.
- **Detector, rebuilt from scratch with the recipe** (six teachers, ensemble
  targets and one student, without the 15 unpublished
  photos of blank paper and 16 card variants):
  - simulated validation pages: word precision / recall 0.8886 / 0.9036
    against 0.8894 / 0.9042 for the published student, fingerprint F1 0.583
    against 0.603, WCC F1 0.265 against 0.275;
  - full reading of 1,963 pages with the published reader (98 test photos:
    the 89 files shared with the Haller-1 test set and 9 volunteer photos;
    147 tuning photos; 1,718 simulated pages): 1,357 seeds exact against
    1,418, 0 wrong verified on both (one volunteer photo more than the
    reader measure above, hence 1,418 against 1,417). The original run trained
    three students with the same recipe and published one, chosen on private
    benchmarks of real photos; on these pages the three read 1,356 to 1,418
    seeds exact. The rebuilt detector's total (1,357) is at the low end of
    that range; on the test photos it reads 61 against 64 (range 61-64), on
    the tuning photos 115 against 124, below the range (122-124). The public
    selection bench of the recipe (2,860 simulated pages) ranks the three
    original students in the same order and keeps the published one (2,013
    exact seeds, against 1,978 and 1,938); the rebuilt student, trained with
    seed 3 only (the default path of the recipe), reads 1,961 there, between
    the other two.

## Versioning

`haller-N` is a new model generation (new networks or weight format);
`haller-N.M` is an improvement within that generation, with the same networks
and weight format (calibration, thresholds, quantization, or a fine-tuning of
a network, as in `haller-2.1`). Each version is a git tag of this repository and a release that carries the weights and their
SHA-256 digests; see [`RELEASING.md`](RELEASING.md) and
[`CHANGELOG.md`](CHANGELOG.md).

## Citation

```bibtex
@software{haller2,
  title   = {Haller-2.1: a handwritten BIP39 seed reader},
  author  = {{Pizza Bitcoiner}},
  year    = {2026},
  version = {haller-2.1},
  url     = {https://github.com/haller-project/haller}
}
```
