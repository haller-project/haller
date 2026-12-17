# Evaluation of Haller-2

This report gives every measurement behind the numbers of the
[model card](../../MODEL_CARD.md): what was read, by which engine, and how the
numbers were computed. It compares Haller-2 with Haller-1 as published.

## 1. Engines

| Name | What it is |
|---|---|
| Haller-1 | the weights of the tag `haller-1` with the engine of the SeedSigner fork as published with them (branch `handwritten-seed`, 2026-11-22) |
| Haller-2 | the weights of this release (`haller-2.bin`, SHA-256 `a073ef30…`) with the engine of the fork |

The accuracy measurements (sections 3 to 7) were read on 2026-12-03 by the engine
of that day, with the weights of this release. The engine changed afterwards,
up to the version published with this release. Each change was checked
against the engine before it, on the same kinds of pages:

| Date | Change of the engine | Check |
|---|---|---|
| 2026-12-03 and 04 | optional review when checksum, fingerprint and WCC agree; memory used by a reading; reading without the C math library; engine in C only | at each step, regression set (84 cases, see section 7) and a sample of 616 fresh pages: readings identical |
| 2026-12-04 | the Word Check Code compared on every candidate line | 1,144 fresh pages: words, fingerprint, status and verification identical; WCC matched on more pages (section 6) |
| 2026-12-11 | faster engine | the 406 pages that take longest to read: results identical bit for bit |
| 2026-12-11 | single-precision arithmetic in the decoding of the fingerprint line | 237 photos (test and tuning) and 1,718 simulated pages: no reading changed; regression set: same decisions |

So the word, fingerprint and status results of sections 3 to 5 hold for the
published engine; section 6 gives the WCC results of the published engine.

## 2. Test pages

**Fresh pages.** Generated after the weights were frozen, with seeds that
appear in no earlier set (checked against 74,137 seeds of every earlier
ground truth). Each engine read them once. Their generators are not
published, so that nobody, including me, trains on them.

**Test-set photos.** The test set has 90 photos: 70 photos of blank cards of
other makers with simulated writing composited on them, 19 photos of
handwritten seeds taken by SeedSigner devices and a phone, and 1 photo sent
by a volunteer of the project's handwriting collection. **Tuning photos**:
147 photos used to choose settings of the engine; they are reported apart and
never count as a test.
Manifest of the test set: [`test-manifest.json`](test-manifest.json),
SHA-256 `9bf0535f62fe7d0c47f6ed7f39ebb390073ed43016e9a50030f4ee987fd70cd0`.
76 of its files are files of the Haller-1 test set, 13 are cards of that set
turned upright, and 1 is new.

**Weighted score.** The share of exact seeds per writing style, averaged with
the weights 0.6 (capitals), 0.3 (lowercase) and 0.1 (cursive): the order in
which Haller recommends the styles. Intervals are 95 % paired bootstrap
intervals over the pages (2,000 draws, stratified by writing).

## 3. Fresh test sets

Exact / words / verified (wrong) / wrong at high trust / not found:

| Bench | Pages | Haller-1 | Haller-2 |
|---|---:|---|---|
| Usual simulated pages | 1,560 | 1,400 / 21,062 / 0 (0) / 3 / 52 | **1,439 / 21,329 / 0 (0) / 1 / 42** |
| Badly framed (cut, close, far, turned, in perspective) | 1,167 | 643 / 11,515 / 0 (0) / 3 / 181 | **675 / 11,947 / 0 (0) / 0 / 132** |
| Adversarial pages (crossed-out words, look-alike words, distractors) | 920 | 690 / 9,695 / 0 (0) / 3 / 38 | **715 / 9,897 / 0 (0) / 11 / 26** |
| Varied supports: SeedSigner cards, other cards, templates, lists | 900 | 297 / 6,959 / 0 (0) / 0 / 237 | **365 / 8,390 / 0 (0) / 0 / 155** |
| Several lists on one page (outside real use) | 240 | 43 / 1,227 / 0 (0) / 0 / 101 | **57 / 1,437 / 0 (0) / 0 / 86** |
| Two tight numbered columns in capitals | 200 | 72 / 1,718 / 0 (0) / 0 / 60 | **75 / 1,856 / 0 (0) / 0 / 52** |
| Lists with a fingerprint line | 1,200 | 960 / 16,206 / 413 (0) / 1 / 71 | **1,042 / 17,631 / 474 (0) / 1 / 28** |
| Adversarial pages with a fingerprint line | 920 | 700 / 9,672 / 530 (0) / 0 / 46 | **759 / 10,378 / 603 (0) / 0 / 35** |
| Numbered lists with a fingerprint line | 800 | 672 / 11,043 / 580 (0) / 0 / 25 | **719 / 11,956 / 679 (0) / 0 / 17** |
| Traps around the fingerprint line | 800 | 592 / 8,517 / 545 (0) / 1 / 107 | **713 / 10,061 / 642 (0) / 0 / 26** |
| Lists with labels and titles | 400 | 123 / 1,611 / 92 (0) / 0 / 249 | **325 / 4,054 / 272 (0) / 0 / 49** |
| Abbreviated words (first 4 letters) | 400 | 148 / 2,880 / 0 (0) / 0 / 107 | **148 / 3,022 / 0 (0) / 0 / 64** |
| Abbreviated words, writing styles of the training | 200 | 73 / 1,486 / 0 (0) / 0 / 54 | **77 / 1,589 / 0 (0) / 2 / 38** |
| 24 words without line numbers | 150 | 11 / 396 / 10 (0) / 0 / 99 | **119 / 3,047 / 118 (0) / 0 / 4** |
| Hard layouts (rows, columns, spacing, close-ups) | 1,536 | 851 / 12,644 / 362 (0) / 2 / 358 | **1,075 / 15,559 / 553 (0) / 1 / 196** |
| Capitals in letter boxes | 240 | 139 / 3,012 / 0 (0) / 4 / 8 | **195 / 3,436 / 0 (0) / 0 / 0** |
| Seeds written in real hands of 53 held-out writers | 152 | 129 / 2,001 / 39 (0) / 0 / 4 | **147 / 2,086 / 54 (0) / 0 / 1** |
| **Total** | **11,785** | **7,543 / 121,644 / 2,571 (0) / 17 / 1,797** | **8,645 / 137,675 / 3,395 (0) / 16 / 951** |

Haller-2 has more exact seeds on 16 test sets and the same number on the
abbreviated words.

Weighted score of the exact seeds, by group:

| Group | Pages | Haller-1 | Haller-2 | Difference [95 % interval] |
|---|---:|---:|---:|---|
| Simulated test sets (the first 13 above) | 9,707 | 65.2 % | **72.8 %** | **+7.7 [+7.0 ; +8.4]** |
| Hard layouts (24 words, hard layouts, letter boxes) | 1,926 | 52.1 % | **72.3 %** | **+20.1 [+18.0 ; +22.3]** |
| Seeds in real hands of held-out writers | 152 | – | – | **+9.9 [+5.3 ; +15.0]** |

The pages of the last group are not independent (several pages per writer):
its interval is optimistic.

## 4. Results by writing

Exact seeds:

| Group, writing | Pages | Haller-1 | Haller-2 |
|---|---:|---:|---:|
| Simulated, capitals | 6,265 | 74.7 % | **78.9 %** |
| Simulated, lowercase | 2,417 | 53.6 % | **68.0 %** |
| Simulated, neat cursive | 1,025 | 42.4 % | **50.8 %** |
| Hard layouts, capitals | 1,261 | 56.8 % | **76.4 %** |
| Hard layouts, lowercase | 665 | 42.9 % | **63.9 %** |
| Real hands of held-out writers, capitals | 81 | 75 | **79** |
| Real hands of held-out writers, lowercase | 71 | 54 | **68** |
| Test-set photos, capitals | 42 | 30 | **32** |
| Test-set photos, lowercase | 33 | 18 | **19** |
| Test-set photos, cursive (neat and fast) | 15 | 4 | **5** |

**Losses by category.** On each fresh test set, by writing and by support, a
category of 30 pages or more counts as lost when its exact seeds drop by more
than 1 % (fewer than 30 pages: by more than one page). Haller-2 loses 5
categories against Haller-1, all on abbreviated words: on the official card
68 → 64 and 35 → 34, on other cards 24 → 23 and 15 → 14, in capitals
143 → 139. None of the lost pages is verified.

## 5. Test-set and tuning photos

| | Photos | Haller-1 | Haller-2 | Difference [95 % interval] |
|---|---:|---:|---:|---|
| Test set: exact | 90 | 52 | **56** | +4 [−1 ; +10]; 2 lost, 6 gained (McNemar p = 0.29) |
| Test set: words | 90 | 939 | **1,076** | **+137 [+62 ; +220]**; 22 pages gain, 3 lose |
| Test set: weighted score | 90 | 61.9 % | **66.3 %** | +4.4 [−2.0 ; +11.3] |
| Tuning set: exact | 147 | 117 | **124** | +7 [−1 ; +15] |
| Tuning set: words | 147 | 1,892 | **1,966** | +74 [−51 ; +209] |
| Verified (wrong), both sets | 237 | 36 (0) | 36 (0) | |

Most of these photos carry no fingerprint line, so few can be verified. On
the test-set photos, 70 of 90 carry simulated writing: the writing styles of
section 4 count them with the photos of real handwriting. The manifest
lists 2 photos of unknown writing, counted with the capitals.

## 6. Fingerprint, Word Check Code and optional review

**Cards and pages with a fingerprint and a WCC**, read on 2026-12-03:

| | Haller-1 | Haller-2 |
|---|---:|---:|
| Cards (1,710): exact / verified / not found | 890 / 682 / 385 | **1,223 / 1,091 / 46** |
| Pages with words, fingerprint and WCC (400): exact / verified / not found | 187 / 166 / 165 | **339 / 313 / 20** |

Haller-1 does not read the Word Check Code. It never offers to skip the
review.

**Optional review, published engine.** The WCC is compared on every candidate
line since 2026-12-04. The rule was set before the fresh pages were read:
no wrong seed and no trap page may be offered the optional review; words,
fingerprint and status unchanged on every page; a significant gain of WCC
matches; no slower reading.

| | Before (2026-12-03) | Published engine |
|---|---:|---:|
| 1,144 fresh pages: WCC matched on a verified seed, among the 358 pages whose WCC is written right (stills at the resolution of the Pi Zero camera path, 1,200 × 1,600) | 129 | **159** (+30, −0; McNemar p = 9e-10) |
| Same, at the resolution of the ESP32-P4 path (960 × 1,280) | 114 | **149** (+35, −0) |
| Optional review offered: 400 pages with words, fingerprint and WCC | 92 | **114** |
| Optional review offered: 1,710 cards | 500 | **693** |
| Optional review offered on a wrong seed, or on one of the 56 fresh pages whose WCC is written wrong | 0 | **0** |

**Bound.** The review is optional only for a verified seed: a wrong seed must
first match the fingerprint by chance (at most 1e-6 per scan, model card).
Its WCC must then match on one of the lines compared, at most 12. On 1,488
tuning pages (distinct from the fresh pages above), the WCC of 298,500 wrong
seeds close to the true one (one or two words changed, valid checksum) never
passed on any line; the highest probability was 1.3e-2, against a threshold
of 0.5. By the rule of three, the 95 % upper bound is 1.0e-5 per wrong seed.
If the two checks are independent, a wrong seed is offered the optional
review with a probability of the order of 1e-11 per scan. On 240 trap pages
of the same tuning set (a WCC wrong by one letter, or the WCC of another seed),
the code of the true seed never reached the threshold.

## 7. Trust level and safety

| | Haller-1 | Haller-2 |
|---|---:|---:|
| Wrong verified, all fresh pages, test-set and tuning photos | 0 | **0** |
| Wrong seeds shown at the high trust level, 17 fresh test sets | 17 | **16** |
| Readings at the high trust level: right / all | – | **4,073 / 4,089 (99.6 %)** |
| Most seeds compared with the fingerprint in one scan | 3 | **3** |

The engine grades each reading with a trust level, shown to the user. Of
the 16 wrong seeds at that level, 11 are on adversarial pages built to give a
wrong seed with a valid checksum (8 with crossed-out words, 3 with
look-alike words); 15 have one word replaced by a close BIP39 word. Each trust
level promises a minimum share of right seeds (90 % at the high level); on
every fresh test set, the measured share is not
significantly below it (Wilson 95 % bound).

**Regression set** of the fork (one page per fixed problem): 84 cases at the
time, among them photos that are not published; Haller-1 as published failed
10 (2 by an error of the engine), Haller-2 failed 2. The fork publishes the
cases drawn on synthetic pages (`tests/handwriting_regression`).

## 8. Speed

**Raspberry Pi Zero** (ARMv6, one core at 1 GHz). The same 17 photos of
handwritten seeds serve for every timing (the series of the Haller-1 model
card). The engines read them alternately, photo by photo, with the C library
alone (application not running), compiled once:

| Date | Engines | Total | Median | Slowest |
|---|---|---:|---:|---:|
| 2026-12-03 | Haller-1 as published / Haller-2 of that day | 251.9 s / **123.1 s** | – | – |
| 2026-12-11 | Haller-2 before / after the faster engine, two passes | | 6.19 s / **6.12 s** | |

Single precision then changed the total time of the series by −1.0 % (two
passes on two devices). Each change of the engine was measured on the same series and kept only if
the Pi Zero was not slower (median and slowest photo within 2 %). The
published engine reads a photo of the series in 6.1 s at the median.

**ESP32-P4** (two RISC-V cores at 400 MHz). The 16 sample pages of the
board's demonstration set, read by the application on the board, two passes,
2026-12-12: 5.20 s per page (of which 4.93 s in the engine). On 80 test
inputs, both networks give the same outputs as on x86, on one and on two
cores.

## 9. Reproducibility of the weights

**Reader** (recipe [`recipes/haller-2-reader`](../../recipes/haller-2-reader/README.md),
run from scratch, 2026-12-14):

| Measure | Recipe | Published | Published reader, 3 training runs with different random seeds |
|---|---:|---:|---|
| 1,872 BIP39 words cut from tuning photos, weighted score | 93.63 % | 93.49 % | 93.38-93.51 % |
| WCC lines of the tuning set, true code at probability ≥ 0.5 | 45.3 % | 45.1 % | 44.6-45.3 % |
| Full reading of 1,962 pages (97 test photos, 147 tuning photos, 1,718 simulated pages) with the published detector: exact seeds | 1,415 | 1,417 | – |
| Same: wrong verified | 0 | 0 | – |

Paired difference on the real words: +0.14 point (95 % interval −0.55 to
+0.85). Full reading: 17 seeds lost, 15 gained (exact McNemar test,
p = 0.86). The 97 test photos of this run are the 89 files shared with the
Haller-1 test set and the 8 volunteer photos received by then. The word
measure reads cropped words; section 5 counts the words of whole scans.

**Detector** (recipe [`recipes/haller-2-detector`](../../recipes/haller-2-detector/README.md),
six teachers and the student from scratch, without the 15 unpublished photos
of blank paper and 16 card variants; run on 2026-12-16). The
full reading uses the published reader and engine; only the detector and its
height factor change (1.087 measured by the recipe, 0.957 for the published
detector; the factor only rescales the word crops to the engine's thresholds,
and it is measured, not tuned).

| Measure | Recipe | Published | Original run: 3 students, the published one included (same pages, reader and engine) |
|---|---:|---:|---|
| Simulated validation pages: word precision / recall | 0.8886 / 0.9036 | 0.8894 / 0.9042 | 0.888-0.893 / 0.904-0.906 |
| Same: fingerprint F1 / WCC F1 | 0.583 / 0.265 | 0.603 / 0.275 | – |
| Full reading of 1,963 pages: exact seeds | 1,357 | 1,418 | 1,356-1,418 |
| 98 test photos: exact seeds / words read correctly (of 1,656 written) | 61 / 1,072 | 64 / 1,184 | 61-64 / – |
| 147 tuning photos: exact seeds / words read correctly (of 2,148 written) | 115 / 1,878 | 124 / 1,966 | 122-124 / – |
| 1,718 simulated pages: exact seeds | 1,181 | 1,230 | 1,172-1,230 |
| Wrong verified, all pages | 0 | 0 | 0 |

The 98 test photos are the 89 files shared with the Haller-1 test set and 9
volunteer photos (one more than the reader measure above, hence 1,418 against
1,417 for the published networks); the 2,148 tuning words are every word
written on the 147 tuning photos, not the 1,872 cropped BIP39 words of the
reader measure. Paired comparison on all pages: 125 seeds lost, 64 gained
(exact McNemar test, p = 1.1e-5); difference −61 exact seeds (95 % bootstrap
interval −88 to −35). The rebuilt detector keeps the safety result (no wrong
verified result on the 1,963 pages) but reads fewer seeds than the published
one. Its total is at the low end of the three students of the original run,
and it is below them on the tuning photos. That run published the best of
its three students on private benchmarks, and it also saw the 15 photos and
16 variants that are not published. The rebuild trained one student only
(seed 3), which is the default path of the recipe. The detector's training
is not bit-reproducible (cuDNN benchmark mode, bf16 autocast), the public
data differ from the original ones, and the published student was trained on
another machine, so even the same seed does not give back its weights.

The optional full path of the recipe trains three students and selects one
with a public bench of 2,860 simulated pages (step 9 of the recipe; same
published reader and engine). The three
students of the original run read 1,938 (seed 1), 1,978 (seed 2) and 2,013
(seed 3, published) seeds exactly, with no wrong verified result: the same
order as on the 1,963 pages above, and the bench keeps the published student.
The rebuilt student reads 1,961, between seed 1 and seed 2.

**Exact steps.** The published float weights of both networks
(`recipes/haller-2-reader/data`, `recipes/haller-2-detector/data`) quantize
to the published int16 files bit for bit; `haller-2.bin` is packed again bit for bit
by the fork from the two `.npz` files.
