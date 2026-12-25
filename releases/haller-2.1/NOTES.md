# Haller-2.1

A minor release of Haller, the reader of handwritten BIP39 seeds used by the
SeedSigner fork [`seedsigner-haller`, branch `handwritten-seed`](https://github.com/haller-project/seedsigner-haller/tree/handwritten-seed).
On web photos of real stamped metal plates (13 sources), Haller-2.1 reads
about 9 more seed words in 100 than Haller-2 (57.1 % instead of 48.1 %, 95 %
interval +2.5 to +17.5 points). It read no whole metal seed exactly, and
engraved plates and letter tiles change little. On paper, its results do not
differ significantly from those of Haller-2.

**Status: proof of concept.** Haller saves you typing your words; it never
replaces reading them. Writing the master key fingerprint (BIP32, 8
hexadecimal digits) and the Word Check Code (WCC) next to the words is
recommended, not required. A seed is announced as **verified** only when the
fingerprint is read and matches. Even then, compare the words with your
backup: the fork offers to skip the comparison only when the WCC also
matches, and the comparison stays recommended. In every other case,
including a plate without a fingerprint, you compare every word.

## What changes from Haller-2

- **The reader only.** I fine-tuned the Haller-2 reader once more. 15 % of
  its training word images were replaced by words stamped into metal plates,
  cut from synthetic photos of stamped seed plates. The word detector, the
  engine, the network sizes and the weight format do not change.
- **Stamped metal plates.** On photos of real stamped plates found on the
  web (13 sources), the reader reads 57.1 % of the seed words instead of
  48.1 % (+8.9 points, 95 % interval +2.5 to +17.5). These words are cut at
  their known position, without the detector. Read end to end, on 17
  sources, 35.3 % of the words of a plate are found and read instead of
  28.9 %. On the 2 sources that show a whole seed, neither version read the
  seed exactly. These photos were used to judge how realistic the renders
  looked. Every candidate reader was also read on them, and earlier results
  on them guided the share of metal images and the filter; the published
  reader was chosen on the paper benches only, and no real photo was used
  for training. A second set of stamped plates, used while developing the
  renderer, shows no gain on seed words read alone (60.0 % → 60.0 %, 5
  sources).
- **Plates collected after the renderer was frozen**, mostly engraved plates
  and letter tiles, change little: seed words read alone 78.6 % → 80.8 % (10 sources,
  not significant). The renderer does not model these kinds. Separately, on a
  whole plate, the detector, unchanged, finds few of their words (15.2 % →
  16.5 %).
- **Paper: no significant change.** 1,418 exact seeds of 1,962 pages instead
  of 1,417, and still no wrong verified result. No writing style loses more
  than 1 %. On the 98 test photos, 62 exact seeds instead of 64 and 1,170
  words read right instead of 1,184: 3 seeds lost and 1 gained, all four
  shown as uncertain by both versions (not significant). Real handwritten
  words read alone (1,872 words of tuning and development photos): 93.49 %
  → 93.94 % (not significant).
- **Regression set**: 2 of the 96 cases of the fork turn from verified to
  not verified (the words are flagged; no wrong verified result).
- **Labels read as words.** Text stamped on a plate that is not a BIP39 word
  (a brand, `KEYS`, `SATS`) can be read as the nearest BIP39 word. On the
  plates collected last (125 label crops, 6 sources), labels read as a
  BIP39 word with a reader score of at least 0.5 rose from 23.1 % to 49.3 %;
  those at 0.95 or more fell from 12.0 % to 7.9 %. 0.95 is the level at
  which the review screen shows a word as sure. On 4 other sources (15 label
  crops), the labels of one source (`ATTK`, read as `ATTRACT`) now reach
  0.95; Haller-2 does the same in the engine's mode for abbreviated words. Compare every
  word with the plate.
- **Abbreviated words.** On the only real plate written with 4-letter
  abbreviations (1 source, 54 crops), the reading in the engine's mode for
  words written as their first 4 letters drops from 98.1 % to 77.8 %. One plate is too little to
  conclude.
- **Same operations.** The engine runs the same operations on networks of
  the same size, so the Haller-2 times are expected to hold: 6.1 s per photo
  at the median on a Raspberry Pi Zero (17 photos), 5.2 s per page on average
  on an ESP32-P4 (16 pages). Measured on an ESP32-P4 board with the
  haller-2.1 weights: 5.2 s per page on average on the same 16 pages, and
  every page gives the same status and the same number of words as on a PC.
  The haller-2.1 weights have not yet run on a Raspberry Pi Zero: the time
  there is expected from the unchanged engine, not measured.
- **Known limit.** A plate holding about 50 word boxes can exceed the memory
  of the engine: the reading stops with an error and no word is shown. This
  was already the case with Haller-2.

The metal measurements rest on few web photos, not on scans by a signing
device. They show a direction, not the rate you should expect on your own
plate. The web photos belong to third parties: they are not redistributed,
and they were deleted after the measurement, so these numbers cannot be
measured again.

## Weights

The files below are attached to this release; check them with
`sha256sum -c --ignore-missing SHA256SUMS`. They have the names and the format of the
Haller-2 files. The fork checks the SHA-256 of `haller-2.bin` against its manifest
`haller-weights.json` each time it loads it: use a fork commit whose
manifest names `haller-2.1`, or replace the blob and the manifest together.

| File | Role | SHA-256 |
|---|---|---|
| `haller-2-detector.npz` | word detector, unchanged since Haller-2 | `327a33b8a1323bc70648c75752c55de6ef664c163f90188332b25a37e868f01e` |
| `haller-2-reader.npz` | multitask reader (364,814 parameters): BIP39 words, fingerprint and WCC, fine-tuned on stamped metal plates | `1ad36b91d247bc4677e9a94ccbb87ebd0c811e114f1154a8aa87903106f5924d` |
| `haller-2.bin` | both networks packed into the single file read by the engine | `6e2a7f0e70fdaac5cdd4320dc10545e65afa1dd19acb7f5606beaf7ff3e7c161` |

`haller-2.bin` is the file shipped in the fork
(`src/seedsigner/resources/haller/haller-2.bin`). The fork packs it again, bit
for bit, from the two `.npz` files and its manifest
`src/seedsigner/resources/haller/haller-weights.json`
(`python -m seedsigner.helpers.haller.bench pack`).

## Results

| Benches | Size | Haller-2 | Haller-2.1 |
|---|---:|---:|---:|
| Real stamped plates, seed words read alone | 409 words, 13 sources | 48.1 % | **57.1 %** |
| Real stamped plates, words found and read on the whole plate | 17 sources | 28.9 % | **35.3 %** |
| Real stamped plates used while developing the renderer, seed words read alone | 5 sources | 60.0 % | 60.0 % |
| Plates collected after the renderer was frozen, mostly engraved or made of letter tiles, seed words read alone | 307 words, 10 sources | 78.6 % | 80.8 % |
| Paper: test photos, tuning photos and simulated pages, exact seeds | 1,962 pages | 1,417 | 1,418 |
| Paper: 98 test photos, exact seeds | 98 pages | 64 | 62 |
| Paper: wrong verified | 1,962 pages | 0 | **0** |
| Real handwritten words read alone, weighted by writing style | 1,872 words | 93.49 % | 93.94 % |

Differences are computed before rounding. Definitions, intervals, the test
sets and the known limits: `MODEL_CARD.md` and `EVALUATION.md`, attached to
this release. The test photos stay private; their manifest is
`test-manifest.json`.

## Reproducing the weights

To use Haller, you do not need to train anything: the weights are attached to
this release. The recipe of the new reader is
[`recipes/haller-2-reader-metal`](https://github.com/haller-project/haller/tree/haller-2.1/recipes/haller-2-reader-metal).
It starts from the training files of the Haller-2 reader recipe and renders
the 2,500 training plates again with `recipes/metal-plates`, from recorded
random seeds and BIP39 test seeds.

- Given the renders used to train the published reader (not distributed),
  the recipe rebuilds its word images bit for bit.
- The filter and the training files are bit for bit with numpy 2.2.4. With
  the numpy 2.5.5 locked by the recipe, the filter keeps one more word image,
  which sits exactly on the threshold, and one training file differs by it.
- The published float weights quantize to the published int16 file bit for
  bit.
- Rebuilt from new renders with one fine-tuning, the reader reads 1,417
  exact seeds of 1,962 pages (published: 1,418), with no wrong verified
  result, and 90.2 % of the seed words of 96 held-out rendered plates
  (published: 89.8 %).

## License

Code and weights: MIT. Third-party data keep their own licenses, listed in
`NOTICE.md`.
