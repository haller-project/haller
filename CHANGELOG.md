# Changelog

Versions of the Haller weights. `haller-N` is a new training of the weights;
`haller-N.M` is a change without retraining (calibration, thresholds,
corrected quantization). Each version is an annotated git tag and a release
carrying the weights, their SHA-256 digests, the model card, the recipe and
the evaluation report (see `RELEASING.md`).

## Unreleased

Recipes only; the weights do not change.

- `haller.generate` draws the case of a word before its line number again
  when no fingerprint is drawn (`--hex-share 0`), as when the cursive shards
  c1-c8 of the Haller-1 recipe were made: these shards are reproduced
  exactly again. Shards with fingerprints are unchanged.
- `python -m haller.gnhk download`: GNHK with its pinned file list.
- `haller.strips generate --workers`; `haller.mix train` evaluates in one
  process by default; memory and disk needs of every step of the reader
  recipe; the base reader in int16 in `recipes/haller-2-reader/data`.

## haller-2

Second release: two networks instead of four, weights frozen on 2026-12-03.

- `recipes/haller-1-detector` is no longer in the tree: the Haller-1 detector
  recipe is kept at tag `haller-1`.

- Word detector (`haller-2-detector.npz`, 452,731 parameters, 11 output
  maps): the U-Net of Haller-1 about √2 times wider. Its output channels are
  reassigned: besides words, line numbers and cards, it finds the fingerprint
  line, the Word Check Code line, text that is not part of the seed and
  crossed-out words. Six detectors trained from scratch form a teacher
  ensemble; the published one is a student trained from one of them on the
  ground truth and the averaged output maps of the ensemble, then quantized per
  channel (`recipes/haller-2-detector`).
- Multitask reader (`haller-2-reader.npz`, 364,814 parameters, 38 classes
  with the space): one network reads the BIP39 words, the line numbers, the
  fingerprint and the Word Check Code. A base reader trained from scratch on
  2.4 million strips, fine-tuned on 1.2 million strips with 12 % of Word Check
  Code lines (`recipes/haller-2-reader`).
- New training data: real handwritten words from public photos and datasets
  (Flickr, Wikimedia Commons, EWCCE-DATA, CSAFE, ScaDS.AI German, BAnQ,
  Wielkopolska, CREMMA, Kaggle), NIST SD19 letters, a bank of real words for
  the detector pages; every source downloaded from its official location and
  checked by SHA-256, through an optional local mirror (`haller.sources`).
- `haller-2.bin`: both networks in the one file read by the engine of the
  SeedSigner fork.
- Measured against Haller-1 as published. On fresh simulated pages read
  once: 0 wrong seed among 4,799 verified; exact seeds +7.7 points on usual
  pages and +20.1 points on hard layouts. On the 90 test-set photos (70 with
  simulated writing): 56 exact instead of 52, 137 more words read. Twice as
  fast on a Raspberry Pi Zero
  (`releases/haller-2/EVALUATION.md`); manifest of the private test set in
  `releases/haller-2/test-manifest.json`.
- Recipes rebuild each network from public sources; no dataset is
  redistributed. The reader rebuilt from scratch reads 93.63 % of 1,872
  words cut from private tuning photos, the photos used to choose settings of
  the engine (published reader: 93.49 %).
- Model card of Haller-1 kept in `releases/haller-1/MODEL_CARD.md`.
- Regression set of the SeedSigner fork published (`tests/handwriting_regression`, 28 cases on pages drawn
  for it alone). The Haller-1 notes announced it as upcoming.

## haller-1 (2026-11-22)

First release.

- Word reader, capitals expert (`haller-1-capitals.npz`, 163,557 parameters):
  synthetic words (287 handwriting fonts, EMNIST letters) and GNHK words.
- Word reader, lowercase and cursive expert (`haller-1-lowercase.npz`, same
  architecture): adds 8 shards of cursive-font words, filtered GNHK words and
  BIP39 words generated in GNHK hands by Emuru.
- Word detector (`haller-1-detector.npz`, 223,531 parameters, 11 output
  maps): words, line numbers, card area, corners and kernels, number-word
  links and partial words; trained on simulated cards and lists, simulated
  handwriting composed on photos of blank supports and cards, and GNHK pages
  (`recipes/haller-1-detector`), every shard checked by a variety audit;
  seed 2 of four trainings, quantized per channel; SeedSigner finds the
  words of every photo with it. It replaced two earlier detectors, an 8-map
  one (`bcda59a2…`) and an 11-map one trained on shards made before the
  variety audit (`8ddddf19…`), whose recipes are in the history of
  `recipes/haller-1-detector`.
- Fingerprint reader (`haller-1-fingerprint.npz`, architecture of the word
  readers): the capitals expert fine-tuned on synthetic lines of which half
  are master key fingerprints (`recipes/haller-1-fingerprint`); SeedSigner
  reports a seed as verified only when the fingerprint read matches the one
  of the words.
- Quantization to 16-bit weights and 12-bit activations; reference vectors
  checked bit for bit by SeedSigner's C library.
- Recipe of the exact weights in `recipes/haller-1`; the simulated evaluation
  strips, derived from EMNIST, are regenerated from the official archive
  (`recipes/haller-1/evalsim`) instead of being stored.
- Weights under the MIT License, with the third-party notices of `NOTICE.md`.
- Datasets published with the release under the MIT License: photos of blank
  supports and blank printed cards (detector inputs), and two sets of photos
  of handwritten test seeds generated by gpt-image-2 (not used by Haller-1).
- Measured with the engine of the SeedSigner fork published with this release:
  0 wrong seeds among 2,449 verified by their fingerprint (`releases/haller-1/EVALUATION.md`);
  manifest of the private test set in `releases/haller-1/test-manifest.json`.
