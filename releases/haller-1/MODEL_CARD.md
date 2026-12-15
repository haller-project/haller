# Model card: Haller-1

This is the model card of the previous version, as released with the tag
`haller-1`. The current version is described in [`MODEL_CARD.md`](../../MODEL_CARD.md).

Haller-1 is the first release of Haller, the handwritten BIP39 word reader of
the handwritten seed reader of a SeedSigner fork. It is made of four small
networks, run offline on the device in 16-bit integer arithmetic by
SeedSigner's C library.

| | |
|---|---|
| Version | `haller-1` (git tag of this repository) |
| Release date | weights frozen on 2026-11-21, engine measured on 2026-11-22; published with the tag |
| Status | proof of concept; not proposed upstream to SeedSigner |
| License of the weights | MIT, with the notices of [`NOTICE.md`](../../NOTICE.md) |
| Recipe | [`recipes/haller-1`](../../recipes/haller-1/README.md) (word experts), [`recipes/haller-1-detector`](https://github.com/haller-project/haller/tree/haller-1/recipes/haller-1-detector/README.md) (at tag `haller-1`), [`recipes/haller-1-fingerprint`](../../recipes/haller-1-fingerprint/README.md) |
| Contact | issues of this repository |

## Components

| File | Role | Architecture | Parameters | Input | SHA-256 |
|---|---|---|---|---|---|
| `haller-1-capitals.npz` | word reader, capitals expert: reads every photo | 4 convolutional blocks (16/32/64/64 channels) and 2 dilated 1-D convolutions (128), CTC over 37 classes (blank, a-z case-insensitive, 0-9) | 163,557 | word strip, 32 px high, at most 256 px wide | `2e9275f1acd0d347437e856160430e96a283ec484a48ab96a2ea1ca91531fe14` |
| `haller-1-lowercase.npz` | word reader, lowercase and cursive expert: second reading of the photos whose seed is not valid, alone and blended with the capitals expert | same as above | 163,557 | same | `5d340b354ced032992cb474f03bcc0b063f24ee8e1446d2953203b778652e509` |
| `haller-1-detector.npz` | word detector: words, line numbers, card area, card corners and kernels, number-word links and partial words, on every photo | U-Net of 3x3 convolutions (8-16-32-48-64-64-64-64, decoder 32-32-16-8), 11 output maps at half resolution | 223,531 | photo reduced to 288 x 384, grayscale | `b33f6d02f1af87a4aff1cecc73368cc2230c2fa68d0eda977a112df437d501cc` |
| `haller-1-fingerprint.npz` | fingerprint reader: reads the line holding the master key fingerprint (8 hexadecimal digits) written under the words; a seed is verified only when this fingerprint matches the one of the words | same as the word readers, fine-tuned from the capitals expert | 163,557 | line strip, as the word readers | `b92cca552dc0a718d309a98b3e5f7ed6f20ee0be32f92aec8df1804d809de454` |

Parameters are the integer weights and biases of the files (batch
normalization folded). All four use 16-bit weights and 12-bit activations;
the word readers output log-probabilities every 4 input columns, scored
against the 2,048 English BIP39 words by a dictionary decoder; the detector
costs about 300 million multiply-accumulates per photo.

**Engine around the networks** (SeedSigner fork, not part of this release):
words, line numbers and cards found by the detector, lines, columns and order
(`detector.py`), normalization of the ink (`preprocess.py`), decoding against
the BIP39 list, temperature 2.2 on the word scores, BIP39 checksum analysis
over the 512 most likely combinations, fingerprint check, and the trust gauge
that decides which words are marked uncertain. The numbers below measure the engine with
these weights; a change in the engine changes them.

## Intended use

- Reading a BIP39 seed of 12 to 24 English words written by hand, on an
  official SeedSigner seed card or on a free list (blank or ruled paper, one
  or two columns, numbered or not), from a photo taken by the device camera.
- On an offline signing device: photos stay in memory, nothing is sent.
- **The user reviews every word against the paper** unless the seed is
  verified: the fingerprint written with the words is read and matches them.
  Without it, a seed can be wrong while the checksum passes; the reader is
  an input aid.

Out of scope: languages other than English BIP39; non-BIP39 secrets;
screenshots or printed text; reading without the review step; any use where a
wrong word could move funds without a human check.

## Training data

All training data of Haller-1 are public or synthetic: no photo taken by a
user of the reader and no photo of a participant is used. Details and licenses: [`NOTICE.md`](../../NOTICE.md),
[`README.md`](../../README.md#data).

| Data | Capitals expert | Lowercase expert | Detector |
|---|---|---|---|
| Synthetic words: 287 handwriting fonts (Google Fonts) and EMNIST letters, written on paper and "photographed" (lighting, blur, noise, JPEG); 60 % BIP39 words, 40 % other words | 24 shards of 50,000 | the same 24 shards | — |
| Cursive words: 115 joined-script fonts, 85 % lowercase | — | 8 shards of 50,000 | — |
| GNHK train split (real handwriting, CC BY 4.0), word crops | yes | yes, after an error filter | — |
| BIP39 words in the hands of GNHK writers, generated by Emuru and checked by a vision model | — | 12,744 words and 3 compositions | — |
| Simulated photos of seed cards and lists (same fonts and EMNIST letters; framing defects: cut, close, far, turned, in perspective, among other cards, under shadows and uneven light) | — | — | 122 shards of 1,000 pages (121 for training, 1 for validation), audited for variety; 191 pages out of the plausible ranges removed |
| GNHK train pages, with their word boxes | — | — | yes |
| Simulated handwriting composed on photos of blank supports (162) and of official SeedSigner cards (52 photos, 258 variants) | — | — | 16 shards of 1,000 pages, audited for variety |

Evaluation fonts and the EMNIST test split are excluded from
training. No real photo of a seed is used in training or in the choice of a
training epoch.

### Data publication

The training data are published in full, with their generators: simulated
data in the recipes, and the photos of blank supports and blank printed cards
as datasets of the release (MIT); from later versions, photos of
participants whose consent explicitly covers publication. Validation data
are published. The test set is not (see [Test set](#test-set)). Policy:
[`RELEASING.md`](../../RELEASING.md#data-publication-policy).

## Evaluation

Full report, with the protocol and every bench:
[`releases/haller-1/EVALUATION.md`](EVALUATION.md).
Engine: `handwritten-seed` branch of the SeedSigner fork as published with
this release (measured on 2026-11-22).

Definitions (per page): **verified**, the fingerprint written with the words
is read and matches the seed, the only state announced as right; **wrong
verified**, verified but not the written seed (the dangerous case);
**exact**, every word displayed is the written one, whatever the trust
level; **words**, words displayed correctly. *Test* benches never served to
choose a threshold, a rule or an epoch.

### Results

Verified (wrong) / exact / words / pages not found:

| Bench | Pages | Result |
|---|---:|---|
| Real photos, test half | 35 | 0 (0) / 30 / 485 / 1 |
| Blank cards of other makers photographed, writing simulated | 70 | 0 (0) / 34 / 716 / 11 |
| Hard real photos taken by the device | 10 | 4 (0) / 7 / 99 / 1 |
| Usual simulated photos | 1,560 | 0 (0) / 1,403 / 21,065 / 44 |
| Badly framed | 1,167 | 0 (0) / 641 / 11,699 / 172 |
| Red team | 845 | 0 (0) / 556 / 8,680 / 47 |
| Lists with a fingerprint line | 1,200 | 397 (0) / 970 / 16,417 / 57 |
| Red team with a fingerprint line | 838 | 478 (0) / 593 / 8,894 / 39 |
| Numbered lists with a fingerprint line | 800 | 564 (0) / 654 / 10,824 / 31 |
| Traps around the fingerprint line | 800 | 541 (0) / 586 / 8,419 / 100 |
| Abbreviated words (first 4 letters) | 400 | 0 (0) / 109 / 2,422 / 116 |

Upside-down simulated pages count as read wrong (the engine no longer turns
a page; 106 of the badly framed photos).

**0 wrong seeds among 2,449 verified** (2,081 on the test benches, 95 %
upper bound 0.14 %; 368 on the tuning benches). A seed matches the
fingerprint line by chance with a probability of at most
1 / (7e-4 x 2^32) = 3.33e-7, whatever the calibration of the networks, and
at most 3 seeds are compared with the fingerprint per photo, both searches
included: at most 9.98e-7 per photo.

### Results by writing

115 test photos with real backgrounds (real test half, cards with simulated
writing, hard device photos), exact seeds: capitals 41 of 54, lowercase 21 of
37, neat cursive 6 of 20, fast cursive 1 of 2.

### Test set

The real photos of the test benches are kept private while they are in use,
so that they do not reach the training data of later models, ours or
others', and keep measuring reading on unseen handwriting; the web images
are not ours to redistribute.

| | |
|---|---|
| Manifest | [`releases/haller-1/test-manifest.json`](test-manifest.json): SHA-256 of each of the 115 files, composition by world, source, writing, support and number of words; no image, no seed |
| SHA-256 of the manifest | `8091a21f79b37b3160c8ca9d8681a9def4a5ddbecc0705573319785feb91c0a9` |
| Evaluation code | the reading engine of the SeedSigner fork, `read_seed` |
| Other models | evaluated on the same set on request (issue of this repository) |
| Publication | when a later version replaces the set, except photos without a consent to publication and web images (listed by source) |

### Word strips

Most probable BIP39 word, quantized networks run by the C library, on the
9,156 simulated evaluation strips regenerated by the recipe: 96.32 %
(capitals expert), 96.13 % (lowercase expert).

### Trust gauge

Announced share of fully right seeds: level 3 at least 90 %, level 2 at least
40 %, chosen on simulated tuning pages; the measured share is at or above it
on every bench but two, neither difference significant (red team with a
fingerprint line, level 2: 19 of 62; traps around the fingerprint line,
level 3: 3 of 4). A reading whose order stays ambiguous gets level 1.

### Speed

Raspberry Pi Zero (ARMv6, single core), SeedSigner's C library, reading alone
(the running application adds about 5 %), 17 real photos (13 taken by the
device): 5.9 to 54.2 s, median 13.6 s; 12-word cards 5.9 to 8.6 s; 12-word
lists verified by their fingerprint 13.6 to 25.2 s.

## Known limitations

- **A valid checksum does not prove a correct reading.** One random wrong
  combination of words in 16 passes the checksum of a 12-word seed (1 in 256
  for 24 words). Only a matching fingerprint makes a seed verified; without
  it, adversarial or unlucky pages can still produce a wrong seed at a high
  trust level. The review against the paper is required.
- **Fake cards.** Part of a plain sheet can be taken for a seed card; its
  words are then read as another document and every word is uncertain.
- **Orientation.** The page must be upright in the photo: slants and
  perspective are followed, a page upside down or turned a quarter turn is
  not read.
- **Abbreviated words.** Words written with their first 4 letters are read,
  less well than full words (109 of 400 abbreviated test pages exact); short
  words in spaced capitals are often not found.
- **Faint letters.** The normalization keeps ink above a share of the darkest
  stroke; letters written with a skipping pen or very light pressure at the
  start or end of a word can vanish, and the rest of the word can be read with
  confidence as another BIP39 word (for example ADDRESS read as DRESS). Write
  with dark, even ink.
- **Truncated words.** A word cut by the frame of the photo, by a large gap
  inside the word, or by a crop that misses its ends is the main source of
  confident wrong readings.
- **Fast cursive** is read worst; lowercase and cursive less well than
  capitals; uncertain words are marked.
- **Two-column lists.** The order (column by column or row by row) is decided
  by the line numbers when they are written; two bands of words without
  numbers are also read band by band; when two orders give a plausible seed
  and neither the numbers nor the fingerprint choose, the trust is low and
  every word is to be compared. Columns written very close
  together can be read as one.
- **Layouts with three columns or more and several documents in the photo**
  often fail; **seed cards of other makers** are read less well than
  SeedSigner's (34 of 70 exact on the bench of photographed blank cards with
  simulated writing).
- **Look-alike words** (shop and ship, review and renew, item and ten): a
  confident wrong reading is possible when the writing is ambiguous.
- **Crossed-out words and corrections** can be read instead of the
  correction.
- **Blurry photos, very small writing**: the page is not found or the words
  are not read; the user is asked to take the photo again.
- **Evaluation coverage.** Real photos are few compared with simulated ones,
  and come from a small number of writers; see the counts above.

## Ethical and security considerations

A seed phrase gives full control of the funds it protects. The reader is meant
for an offline device that keeps photos in memory only. The weights contain
no seed and were trained on no real seed. Test seeds used for evaluation are
random, valid and never used for funds; the photos of the test set are not
published while the set is in use.

## Reproducibility

The recipe rebuilds the published weights from public inputs:
[`recipes/haller-1/README.md`](../../recipes/haller-1/README.md). Quantization and
the reference vectors are reproduced byte for byte from the published float
models; training on a GPU gives models of the same level, not the same bits.
The simulated evaluation strips, derived from EMNIST, are not stored: they
are regenerated identically from the official EMNIST archive
(`recipes/haller-1/evalsim/regenerate.sh`).
The detector recipe, [`recipes/haller-1-detector/README.md`](https://github.com/haller-project/haller/tree/haller-1/recipes/haller-1-detector/README.md)
(at tag `haller-1`),
gives the frozen code of its 138 training and validation shards, the variety
audit of each of them, their content digests and the manifest of the photos
they were composed on, and gives the shipped detector byte for byte from its
published float model and per-channel activation ranges.

## Versioning

`haller-N` is a new training of the weights; `haller-N.M` is a change without
retraining (calibration, thresholds, corrected quantization). Each version is
a git tag of this repository and a release that carries the weights and their
SHA-256 digests; see [`RELEASING.md`](../../RELEASING.md) and
[`CHANGELOG.md`](../../CHANGELOG.md).

## Citation

```bibtex
@software{haller1,
  title   = {Haller-1: a handwritten BIP39 word recognizer},
  author  = {{Pizza Bitcoiner}},
  year    = {2026},
  version = {haller-1},
  url     = {https://github.com/haller-project/haller}
}
```
