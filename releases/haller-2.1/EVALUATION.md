# Evaluation of Haller-2.1

This report gives every measurement behind the numbers of the
[model card](../../MODEL_CARD.md) for `haller-2.1`. Haller-2.1 changes one
thing: the reader. It is the Haller-2 reader fine-tuned once more, with 15 %
of its training strips (word images cut to the reader's 32-pixel height)
cut from synthetic photos of stamped metal seed plates ([recipe](../../recipes/haller-2-reader-metal/README.md)). The
detector, the engine, the network sizes and the int16 format are those of
Haller-2. The question of this report is therefore twofold: does Haller-2.1
read stamped metal plates better, and does it read paper as well as
Haller-2?

## 1. Engines

| Name | What it is |
|---|---|
| Haller-2 | the weights of the tag `haller-2` (`haller-2.bin`, SHA-256 `a073ef30…`) |
| Haller-2.1 | the weights of this release (`haller-2.bin`, SHA-256 `6e2a7f0e…`): the detector of Haller-2 and the new reader |

Both are read by the same engine, the one of the SeedSigner fork published
with this release; only the weights differ. Every comparison below is paired:
the same pages or crops, read once by each.

**How the reader was chosen.** Several fine-tunings were trained (5 % or
15 % of metal word images, with or without the filter of illegible images,
two versions of the plate renderer, and a control without metal images with
two random generator seeds). Every candidate was also read on the real
plates of section 3, and earlier results on set A guided the share of metal
images (5 or 15 %) and the filter. The published one was chosen on the
paper benchmarks of section 2 and the regression set only. Photos of real
plates (sets A and B of section 3) guided the work on the renderer; none
was used for training. Fine-tuning the detector on rendered
plates was also tried and dropped: every detector fine-tuning, even without
metal pages, lost 25 to 40 exact seeds of the 1,962 pages of section 2.

## 2. Paper

Full reading of 1,962 pages by the engine of the fork, once with each set
of weights:

- **98 test photos** (private, manifest [`test-manifest.json`](test-manifest.json),
  SHA-256 `5db61e2e19ebd3ac7b48784840ff593b4d09c41df179614c593a30c9f8ae36e0`):
  the 90 photos of the Haller-2 test set and 8 photos sent later by
  volunteers of the project's handwriting collection. 70 of the 98 are
  photos of blank seed cards sold by other makers, with simulated writing
  composited on them; 28 carry real handwriting;
- **146 tuning photos** (private): photos used to choose settings of the
  engine, reported apart;
- **1,718 simulated pages**: fresh pages of the Haller-2 evaluation and a
  library of hard layouts, generated with BIP39 test seeds used nowhere
  else.

These 1,962 pages differ slightly from those of the Haller-2 reproducibility
measure (97 test and 147 tuning photos): one more volunteer photo joined the
test set, and one tuning photo was set aside because a published copy of it
belongs to the test set.

| Pages | Measure | Haller-2 | Haller-2.1 |
|---|---|---:|---:|
| 98 test photos | exact seeds | 64 | 62 |
| | words read right | 1,184 | 1,170 |
| 146 tuning photos | exact seeds | 123 | 123 |
| | words read right | 1,954 | 1,954 |
| 1,718 simulated pages | exact seeds | 1,230 | 1,233 |
| | words read right | 26,045 | 26,046 |
| All 1,962 pages | exact seeds | 1,417 | 1,418 |
| | verified | 673 | 673 |
| | **wrong verified** | **0** | **0** |
| | fingerprint and WCC both match (the fork offers to skip the comparison; it stays recommended) | 273 | 274 |

Paired: 11 seeds lost and 12 gained over the 1,962 pages (exact McNemar
test, p = 1); on the test photos, 3 lost and 1 gained (p = 0.62; difference
−2 exact seeds, 95 % bootstrap interval −6 to +2). Neither difference is
significant. The four test photos that changed are read at the lowest trust
levels by both versions, with every word shown as uncertain, and none is
verified. Two control fine-tunings without metal images read 63 and 60
exact seeds on the 98 test photos: any fine-tuning of the reader moves these
borderline pages.

By writing (exact seeds, all pages): capitals 641 → 640 of 835, lowercase
564 → 565 of 766, neat cursive 181 → 183 of 323. No writing style loses more
than 1 %. The other 38 pages are fast cursive (2) or of unknown writing
(36).

**Real handwritten words, read alone** (private: 1,872 BIP39 words of known
writing style, cut from volunteers' tuning and development photos, none
from the test photos; each word is read by the reader with the BIP39
dictionary; score weighted capitals 0.6, lowercase 0.3, neat cursive 0.1):
93.49 % → 93.94 %, paired difference +0.45 points (95 % bootstrap interval
−0.16 to +1.06), not significant. Capitals 94.5 % → 94.8 % (1,404 words),
lowercase 92.3 % → 93.2 % (324), neat cursive 91.0 % → 91.0 % (144).

**Regression set** of the fork (one page per fixed problem; 96 cases in use,
among them photos that are not published): every case Haller-2 passes is
passed by Haller-2.1, except two that turn from verified to not verified.
Both readings stay safe:

- a page of neat cursive where the new reader reads two words with a cursive
  `s` as other words (`sun` → `mom`, `snack` → `march`). It marks both words
  as uncertain, and the fingerprint, read right, does not match: the seed is
  not verified and the user compares each word. A control fine-tuning
  without any metal strip flips the same case: it is noise of the
  fine-tuning on a fragile letter of the least recommended style;
- a page with two fingerprints written in an ornate decorative font, barely
  legible to a person, where Haller-2 already misread 2 of the 8 characters
  and still verified through the search over the fingerprint readings. The
  new reader also misreads the first character, so the seed is no longer
  verified; its 12 words are read right.

No case of the regression set ends as a wrong verified result.

## 3. Real stamped plates

There is no public set of photos of real metal seed plates, and none taken by
a SeedSigner. The measurements below use photos found on the web (product
photos, guides, forum posts) of plates holding test seeds or demonstration
words. Each photo was framed as a SeedSigner holds a plate (the plate filling
70 to 97 % of the width of a portrait frame) and passed through the model of
the SeedSigner camera used by the plate renderer (blur, noise, grayscale,
JPEG). The photos belong to third parties: they are not redistributed, only
aggregate numbers are given, and they were deleted after the measurement.
Unlike the test photos of section 2, these sets have no manifest: the
numbers of this section cannot be checked by others. Every rate on real
plates is the mean of the per-source rates: each source weighs the same,
whatever its number of words or crops.

Three sets, by how much they influenced the work:

| Set | Photos | Role during the work |
|---|---:|---|
| A | 97 | used to judge how realistic the renders looked; earlier results on it guided the share of metal images and the filter; never used to train or to choose the published reader |
| B | 62 | used while developing the renderer (its errors were studied); the least independent |
| C | 29 | collected after the renderer was frozen; read by every candidate reader, never used to change the renderer, to train or to choose the reader: 10 engraved plates, 9 letter-tile plates and 10 of other kinds; the renderer does not model the first two kinds |

A **source** is the origin of a photo series (one maker's product page, one
post): photos of a source share a plate, a light and a camera, so the 95 %
intervals are bootstrap intervals over sources, not over words.

Measures:

- **Seed words, read alone**: each written BIP39 word is cut as the engine
  cuts around a word box and read by the reader with the BIP39 dictionary;
  the share of words read right.
- **Words found on the whole plate**: the whole framed photo read by the
  engine (detector, then reader); the share of the written words found and
  read right.
- **Characters**: the character error rate of the reader without the
  dictionary, on every stamped token (seed words, prefixes, labels such as
  `HODL`): 0.64 means 64 character errors per 100 characters.

| Set | Measure | Sources | Haller-2 | Haller-2.1 | Difference (95 % interval) |
|---|---|---:|---:|---:|---|
| A | seed words, read alone | 13 | 48.1 % | **57.1 %** | +8.9 (+2.5 to +17.5) |
| A | words found on the whole plate | 17 | 28.9 % | **35.3 %** | +6.4 (+2.7 to +10.2) |
| A | character error rate | 33 | 0.64 | **0.52** | −0.12 (−0.20 to −0.05) |
| B | seed words, read alone | 5 | 60.0 % | 60.0 % | 0 |
| B | words found on the whole plate | 12 | 25.6 % | 26.7 % | – |
| B | character error rate | 6 | 0.56 | 0.50 | – |
| C | seed words, read alone | 10 | 78.6 % | 80.8 % | +2.2 (−2.3 to +8.6) |
| C | words found on the whole plate | 29 | 15.2 % | 16.5 % | +1.2 (+0.2 to +2.7) |
| C | character error rate | 18 | 0.58 | **0.48** | −0.10 (−0.17 to −0.04) |

The character error rate counts the token `HODL`, which the training
plates often carry and which many real plates repeat as a decoration; on
`HODL` alone, set A goes from 0.91 to 0.62 (10 sources). The seed-word
rows do not include `HODL`.

Differences are computed before rounding. Set B has too few sources for an
interval on most measures. The number of sources differs between measures of
one set: a source counts only for the measures its photos allow (some photos
show no seed word, others are too close-up for a whole-plate reading).

By kind of plate, Haller-2 → Haller-2.1 (one to five sources per kind, so
these numbers only show a direction; each kind is computed over its own
sources, and the kind rows do not add up to the set rows):

| Kind | Seed words read alone | Words found on the whole plate |
|---|---|---|
| Stamped plate with a printed grid | 35.4 → 53.8 % | 25.8 → 31.3 % |
| Stamped blank plate | 48.3 → 61.7 % | 27.4 → 37.6 % |
| Stamped plate, grooves filled with marker | 95.6 → 100 % | 48.2 → 49.6 % |
| Stamped tags | 31.2 → 37.5 % | – |
| Engraved plate (set C) | 91.8 → 91.8 % | 18.3 → 18.5 % |
| Letter tiles (set C) | 87.2 → 88.8 % | 13.8 → 15.4 % |

What this shows:

- On stamped plates, the kind the renderer models, Haller-2.1 reads about 9
  more seed words in 100 and finds about 6 more words in 100 on whole
  plates (set A).
- On engraved plates and letter tiles (set C), the reader changes little.
  Separately, on whole plates of these kinds the detector, unchanged, finds
  few words.
- Whole seeds: only 2 sources show a whole seed at the scale of a scan. No
  weights read either of them exactly; nothing was verified, rightly or
  wrongly. One real plate with about 50 word boxes exceeds the memory of the
  engine, with both weights: the reading stops with an error and shows no
  word.
- These are web photos, not scans by a signing device, and few sources. The
  numbers measure a direction, not the reading rate a user should expect.

**Confident words.** The review screen shows a word as sure only when its
probability in the seed analysis is at least 0.95. That probability combines
the reader scores over every seed that passes the BIP39 checksum; the
numbers below use the reader score of one isolated crop, an approximation
of what the screen would show. On every set of real plates, no seed word or
4-letter prefix read alone reached a score of 0.95 while wrong,
for Haller-2 or Haller-2.1; on 96 rendered plates held out during the work,
no seed word did, and wrong prefixes did on 0.3 % (Haller-2) and 0.1 %
(Haller-2.1) of the crops. With a weaker threshold (probability of the best
word at least 0.5), wrong seed words are as frequent as with Haller-2 (set
A: 0.5 % → 0.4 %; set C: 6.7 % → 6.7 %).

Labels that are not BIP39 words (such as `SATS`, `BAGS` or `KEYS` on some
plates) cannot be read right by a dictionary reader: a reader that reads
letters better gives the nearest BIP39 word a higher score on them. On set
C (125 label crops, 6 sources), the share of labels read as a BIP39 word
with a score of at least 0.5 rises from 23.1 % to 49.3 %; the share reaching
0.95 falls from 12.0 % to 7.9 %. On set A (15 label crops, 4 sources), the
share reaching 0.95 rises from 0 % to 25 %: one label (`ATTK`) is now read
as `ATTRACT` with a score above 0.95; Haller-2 does the same when
abbreviated words are allowed. On set A, the decoration `HODL` is read as
the BIP39 word `HOLD` with a score of at least 0.5 on 8.5 % of its crops
instead of 1.8 % (491 crops, 10 sources), never at 0.95. A label can
therefore appear on the review screen as a sure word: compare every word
with the plate. A wrong seed is still never announced as verified: that
requires a matching fingerprint.

**Abbreviated words.** One real source of set C carries 4-letter
abbreviations (`STAR`, 54 crops). In the engine's mode for a page written
with the first 4 letters of each word, Haller-2.1 reads 77.8 % of them right
instead of 98.1 %. One plate is too little to conclude; it is a direction
to check when more abbreviated plates are measured.

## 4. Rendered plates

96 rendered plates held out from training, made by the plate recipe with the
model of the training plates and other random seeds (`--seed 42999`,
`data/entropy-test.txt` of the recipe): anyone can render them again.

Seed words read alone (each stamped BIP39 word cut as the engine cuts it,
with the random box errors of the recipe, `haller.metal strips --seed 5`,
then `haller.evaluate`), on the plates rendered again for section 6: 589
seed-word strips (the 741 other strips carry prefixes, line numbers or
`HODL`):

| Reader | Seed words read |
|---|---:|
| Haller-2 | 73.2 % |
| Haller-2.1 | **89.8 %** |
| Haller-2.1 rebuilt by the recipe (section 6) | 90.2 % |

These plates are rendered by the same model as the training plates: this
check measures what the fine-tuning learned on its own kind of image, and
anyone can repeat it.

The gain on rendered plates is about twice the gain on real stamped plates.
Renders remain easier than real plates: Haller-2 reads 73 % of rendered
seed words and 48 % of real ones (set A).

## 5. Speed

The networks, their sizes and the int16 format do not change: the engine runs
exactly the same operations. The reading times of Haller-2 hold (Raspberry Pi
Zero: 6.1 s per photo at the median on the 17 photos of the series; ESP32-P4:
5.2 s per page on average on 16 pages; [Haller-2 evaluation, section 8](../haller-2/EVALUATION.md#8-speed)).
On an ESP32-P4 board, the haller-2.1 weights read the same 16 pages in 5.2 s per page
on average, and every page gives the same status and the same number of words as on a
PC. The Raspberry Pi Zero time was not measured again: the haller-2.1 weights have not
yet run on a Raspberry Pi Zero.

## 6. Reproducibility of the weights

The recipe [`recipes/haller-2-reader-metal`](../../recipes/haller-2-reader-metal/README.md)
was run again from its first step: the 2,596 plates rendered again from the
recorded random seeds and BIP39 test seeds (public `recipes/metal-plates`, Blender
5.2.3), the strips cut, filtered and mixed by `haller.metal`, one
fine-tuning, int16 quantization, packing.

**Exact steps**, checked on the files of the published weights:

- the plates and scenes generated from the seeds and entropy files are those
  of the published training plates;
- given the renders used to train the published reader (not distributed),
  the public tools give its 31,882 word images bit for bit;
- with numpy 2.2.4, the filter keeps the same 22,355 strips and the 6
  mixture shards are the same files. With numpy 2.5.5, which the recipe
  locks, the filter keeps one more strip, exactly on the threshold, and one
  shard differs by that strip;
- the published float weights quantize to the published int16 file bit for
  bit (`--ranges`), and the fork packs `haller-2.bin` from it bit for bit.

**Fresh run.** New renders carry another noise pattern of the path tracer:
31,878 strips (instead of 31,882), 22,360 kept by the filter. The
fine-tuning is not deterministic. The rebuilt reader against the published
one, same benches:

| Measure | Rebuilt | Published Haller-2.1 | Haller-2 |
|---|---:|---:|---:|
| Simulated evaluation strips after epoch 1 / 2 (`eval.npz` of the reader recipe) | 91.73 / 92.06 % | 91.82 / 91.90 % | – |
| 96 held-out rendered plates, seed words read | 90.2 % | 89.8 % | 73.2 % |
| 1,962 pages: exact seeds | 1,417 | 1,418 | 1,417 |
| 98 test photos: exact seeds | 63 | 62 | 64 |
| 146 tuning photos: exact seeds | 122 | 123 | 123 |
| 1,962 pages: wrong verified | 0 | 0 | 0 |

By writing (exact seeds, all pages), the rebuilt reader reads capitals
641, lowercase 563 and neat cursive 182 (Haller-2: 641, 564, 181). On the
regression set it changes two cases: the page with fingerprints in an
ornate font is no longer verified (as with the published reader), and on a
page whose 12 words are all read right, one word falls just under the
confidence threshold, so the trust level drops one step (a control
fine-tuning without metal images changes this case too). The real metal plates of section 3 were not read again: those web
photos were deleted after the first measurement.
