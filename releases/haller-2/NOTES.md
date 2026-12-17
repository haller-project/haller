# Haller-2

Second release of Haller, the reader of handwritten BIP39 seeds used by the
SeedSigner fork [`seedsigner-haller`, branch `handwritten-seed`](https://github.com/haller-project/seedsigner-haller/tree/handwritten-seed).

**Status: proof of concept.** Haller saves you typing your words; it never
replaces reading them. Two optional lines can be written next to the words,
both recommended, neither required: the master key fingerprint (BIP32, 8
hexadecimal digits) and the Word Check Code (WCC, 6 letters that the fork
computes from the words). A seed is announced as **verified** only when the
fingerprint is read and matches. When the WCC matches as well, the fork lets
you skip the word-by-word comparison, which stays recommended; otherwise you
compare every word with your paper.

## What changes from Haller-1

- **Two networks instead of four.** A wider word detector, which also finds
  the fingerprint line, the WCC line, text that is not part of the seed and
  crossed-out words. One multitask reader replaces the two word readers and
  the fingerprint reader of Haller-1, and also reads the WCC.
- **More seeds read exactly,** on the same fresh test pages: +7.7 points on
  simulated pages, +20.1 points on hard layouts, 119 of 150 lists of 24 words
  without line numbers instead of 11, 147 of 152 pages written with real
  words of writers kept out of training instead of 129.
- **Same safety:** 0 wrong seed among 4,799 pages verified by their
  fingerprint.
- **Twice as fast** on a Raspberry Pi Zero: 17 photos of handwritten seeds
  read in 123.1 s instead of 251.9 s; about 6.1 s per photo at the median.
- **Runs on an ESP32-P4** board: 5.2 s per page in the application.
- **Recipes from public sources only,** for both networks: every dataset is
  downloaded from its official source and checked by SHA-256; every synthetic
  image is regenerated from fixed random seeds. No dataset is redistributed.

## Weights

The files below are attached to this release; check them with
`sha256sum -c SHA256SUMS`.

| File | Role | SHA-256 |
|---|---|---|
| `haller-2-detector.npz` | word detector (U-Net, 452,731 parameters, 11 output maps): words, line numbers, cards, fingerprint line, WCC line, other text, crossed-out words, word height, number-word links, words cut by the frame | `327a33b8a1323bc70648c75752c55de6ef664c163f90188332b25a37e868f01e` |
| `haller-2-reader.npz` | multitask reader (364,814 parameters): BIP39 words, fingerprint (8 hexadecimal digits) and WCC | `aed55c75c37505c8dcdcccc0d8d71b7b9ecf362cbed9c89e98b3e7a3a150eeee` |
| `haller-2.bin` | both networks packed into the single file read by the engine | `a073ef30ea0abab6ac7ddbe33631238f409d203fbd1790a809cd2fb6a9d08b17` |

`haller-2.bin` is the file shipped in the fork
(`src/seedsigner/resources/haller/haller-2.bin`). The fork packs it again, bit
for bit, from the two `.npz` files and its manifest
`src/seedsigner/resources/haller/haller-weights.json`
(`python -m seedsigner.helpers.haller.bench pack`).

## Results

Haller-1 as published against Haller-2, same pages, each read once:

| Benches | Pages | Haller-1 | Haller-2 |
|---|---:|---:|---:|
| Wrong verified, fresh pages | 13,895 | 0 | **0** |
| Fresh simulated pages, exact, weighted by writing | 9,707 | 65.2 % | **72.8 %** |
| Fresh hard layouts, exact, weighted by writing | 1,926 | 52.1 % | **72.3 %** |
| Cards with a fingerprint and a WCC, verified | 1,710 | 682 | **1,091** |
| Test-set photos (70 with simulated writing), exact / words | 90 | 52 / 939 | **56 / 1,076** |

"Weighted by writing": share of exact seeds averaged over capitals (0.6),
lowercase (0.3) and cursive (0.1), the order in which Haller recommends the
writing styles. Definitions, intervals, every test set and the known limits:
`MODEL_CARD.md` and `EVALUATION.md`, attached to this release. The test-set
photos stay private; their manifest is `test-manifest.json`.

## Reproducing the weights

To use Haller, you do not need to train anything: the weights are attached to
this release. The recipes are for checking the work and for extending it.

- Reader: `recipes/haller-2-reader` of the repository. Rebuilt from
  scratch, it reads 93.63 % of 1,872 words cut from private tuning photos,
  against 93.49 % for the published reader (paired difference +0.14 point,
  95 % interval −0.55 to +0.85).
- Detector: `recipes/haller-2-detector`. Rebuilt from scratch, it reads the
  exact seed on 1,357 of 1,963 pages (98 test photos, 147 tuning photos,
  1,718 simulated pages) against 1,418 for the published detector, with no
  wrong verified result on either. The original training produced three
  students with this recipe (1,356 to 1,418) and published the one that read
  best on private photos. The
  recipe trains one student (seed 3) by default; on a public bench of 2,860
  simulated pages, expect a result within the range of the three original
  students (1,938 to 2,013 exact seeds; the rebuild read 1,961), not
  necessarily the level of the published one. Its optional full path trains
  three students and keeps one with that bench; run on the three original
  students, the bench keeps the published one.
  Details: `EVALUATION.md` § 9.
- The float weights of both networks, published in the recipes, quantize to
  the published files bit for bit.

## License

Code and weights: MIT. Third-party data keep their own licenses, listed in
`NOTICE.md`.
