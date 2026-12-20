# Haller-2.1 reader: fine-tuning on stamped metal plates

This directory rebuilds the reader of Haller-2.1 (`haller-2-reader.npz` of
the `haller-2.1` release, the second network of its `haller-2.bin`). It is
the Haller-2 reader fine-tuned once more, with 15 % of its training strips
replaced by words stamped into metal plates. The strips come from synthetic
photos of stamped seed plates rendered by
[`recipes/metal-plates`](../metal-plates/README.md). The network, its size
and its int16 format do not change; the detector of Haller-2 is kept as it
is.

Why: a seed stamped into a steel or titanium plate is a common backup. On
web photos of real stamped plates (13 sources), this reader reads 57.1 % of
the seed words instead of 48.1 % for the Haller-2 reader; on paper, the difference is not significant (see
[`releases/haller-2.1/EVALUATION.md`](../../releases/haller-2.1/EVALUATION.md)).

No training images are distributed here. The plates are rendered again from
the recorded `--seed` values and entropy files (the BIP39 test seeds stamped
on them); the other strips come from the recipe of the Haller-2 reader.

| File | Content |
|---|---|
| `config/plates.json` | settings and model keys of the plate renders (the plate model of the published weights) |
| `data/entropy-train.txt` | entropy of the BIP39 test seed of each of the 2,500 training plates, one line per scene index |
| `data/entropy-test.txt` | the same for the 96 held-out test plates |
| `data/haller-2.1-reader-float.npz` | float weights of the published reader (batch normalization folded) |
| `data/SHA256SUMS` | SHA-256 of the files of `data/` and `config/` |

## Steps

```
recipes/haller-2-reader: the 6 shards of the mixture haller-2-reader (1.2 M strips) and its eval.npz
recipes/metal-plates: 2,500 rendered plates (+ 96 held-out plates)
  -> haller.metal strips: the stamped words cut as the engine cuts them (31,882 strips in the published run)
  -> haller.metal filter: strips with an illegible letter dropped (22,355 kept in the published run)
  -> haller.metal mix: 15 % of every shard replaced by metal strips
  -> fine-tuning of the Haller-2 reader: 2 epochs of 1.2 M strips
  -> int16 quantization -> packed with the Haller-2 detector into haller-2.bin
```

| Step | Reproduced | Work |
|---|---|---|
| Plates and scenes (sizes, fonts, words, letters, light, camera pose) | exactly, given the seeds and the entropy files | CPU |
| Renders | the same scenes; the noise of the GPU path tracer differs from one GPU or driver to another | 2,596 renders at 64 path-tracing samples per pixel, GPU |
| Strips, given the renders | exactly (cut by the engine of the SeedSigner fork) | 2,500 plates, one CPU core per process |
| Filter, given the strips | exactly with numpy 2.2.4 (see "Filter") | 31,882 strips |
| Mixture shards, given the strips and the shards of the Haller-2 reader | exactly (seeded draw), with numpy 2.2.4 | 6 shards of 200,000 strips |
| Fine-tuning | same level, not the same bits | 2 epochs of 1.2 M strips, one GPU |
| Quantization of the published float weights | exactly | negligible |

### Memory and disk

| Step | Memory (RAM) | Disk written |
|---|---|---|
| Renders | see [`recipes/metal-plates`](../metal-plates/README.md#requirements) | a few MB per scene, about 8 GB for 2,596 scenes |
| Strips | under 3.5 GB per process (it reads one run folder) | 140 MB per 1,250 plates |
| Filter | under 2 GB | 185 MB |
| Mixture shards | under 4 GB (one shard at a time) | 10 GB (6 shards) |
| Fine-tuning | as the Haller-2 reader without `--fast` (see its recipe); GPU memory under 4 GB | none |

## Environment

The environment of [`recipes/haller-2-reader`](../haller-2-reader/README.md#environment),
plus a second checkout of the SeedSigner fork, branch `handwritten-seed`,
at the first commit that ships the `haller-2.1` weights (its
`src/seedsigner/resources/haller/haller-weights.json` names `haller-2.1`) or
a later one. Its engine cuts the strips (`Bench.word_ink`, tools library) and
packs the weights:

```bash
git clone --branch handwritten-seed https://github.com/haller-project/seedsigner-haller ../seedsigner-current
grep '"version"' ../seedsigner-current/src/seedsigner/resources/haller/haller-weights.json   # haller-2.1
make -C ../seedsigner-current/src/seedsigner/helpers/haller/native tools
```

Only `haller.metal strips` and `bench pack` use this checkout: set
`PYTHONPATH` on those commands only, as below. The training and the
quantization use the environment of the Haller-2 reader recipe and its
older checkout. The plate renders use the
environment of [`recipes/metal-plates`](../metal-plates/README.md#requirements)
(Blender 5.2.3, Python 3.14 with its packages).

## 1. Shards of the Haller-2 reader

Follow [`recipes/haller-2-reader`](../haller-2-reader/README.md#training)
up to the shards of the mixture `haller-2-reader` (`haller.mix prepare ...
--names haller-2-reader --shards 6`). The base reader and the Haller-2 reader
need not be trained: this fine-tuning starts from the published float
weights of the Haller-2 reader, `recipes/haller-2-reader/data/haller-2-reader-float.npz`.
`work/` below holds `haller-2-reader_train_00.npz` to `_05.npz`,
`haller-2-reader_mix.json` and `eval.npz`.

## 2. Plates

```bash
M=recipes/metal-plates; R=recipes/haller-2-reader-metal; W=$PWD/plates
# assets, Blender and the .venv of recipes/metal-plates: recipes/metal-plates, "Step 1"
for part in "a 0" "b 1250"; do set -- $part
  .venv/bin/python $M/generate.py $W/train-$1 --config $R/config/plates.json --assets $W/assets --fonts $W/fonts \
      --blender $W/blender-5.2.3-linux-x64/blender --seed 42001 --entropy $R/data/entropy-train.txt --start $2 --n 1250
done
# held-out test plates, for the check below (not used for training)
.venv/bin/python $M/generate.py $W/test --config $R/config/plates.json --assets $W/assets --fonts $W/fonts \
    --blender $W/blender-5.2.3-linux-x64/blender --seed 42999 --entropy $R/data/entropy-test.txt --n 96
```

`--start` and `--n` split a run into shards on several machines and GPUs;
every scene depends only on `--seed`, its index and its entropy line. The
entropy files hold the test seeds of the plates of the published weights:
they were drawn at random when those plates were made, and are recorded so
that the same words are stamped again.

`config/plates.json` is `config/default.json` of `recipes/metal-plates` as
it was when the published weights were trained: SeedSigner capture mode,
64 path-tracing samples per pixel, marker paint on 15 % of the plates, `HODL` stamped in every slot
on 35 % of them. Its model has no `word_gap` and no `template_print` key:
both were added to the default model later.

## 3. Strips, filter, mixture

```bash
NEW=$PWD:$PWD/../seedsigner-current/src
PYTHONPATH=$NEW python -m haller.metal strips $W/train-a metal-a.npz --seed 21
PYTHONPATH=$NEW python -m haller.metal strips $W/train-b metal-b.npz --seed 22
python -m haller.metal filter metal-a.npz metal-b.npz metal.npz
python -m haller.metal mix work haller-2-reader metal.npz 0.15 work-metal haller-2.1-reader --seed 7
```

**Strips.** Each stamped word of a plate is cut from the SeedSigner image
around the box of its letters, with the random errors of a detector box, and
turned into the reader's 32-pixel ink strip by the engine of the fork itself
(`Bench.word_ink`). With probability 0.3, when the word has a stamped number
on its left, the strip also holds the number and its label is
`<number> <word>`. Labels are the stamped tokens: full words, 4-letter
prefixes, or `hodl`; the `hodl` strips are capped at 20 % of the strips. The
two halves of the training plates were cut with seeds 21 and 22: 31,882
strips in all (16,022 + 15,860).

**Filter.** A stamped letter can be too faint to read, even for a person.
The filter measures each letter on the ink strip and drops a strip whose
weakest letter is under half of its strongest one, or under 75 of 255. I
chose these thresholds on 300 strips of an earlier set of renders, checked by eye,
blind: a strip fails when one letter is clearly under about 70 % of the
strongest, is missing, or the strip is illegible. The filter agrees with that
verdict on 79 % of those strips. I then checked 300 strips of the training
plates of the published weights in the same way. 36 % of them fail. The
filter agrees with the verdict on 67 % of the 300 strips. 28 % of the strips
it keeps still fail. The published weights kept 22,355 strips of 31,882,
computed with numpy 2.2.4. numpy 2.5.5 (the version of
`requirements-lock.txt`) rounds some percentiles differently and keeps one
more strip, whose weakest letter sits exactly on the threshold; the mixture
then differs by one strip. To get the published files bit for bit, run the
filter and the mixture with numpy 2.2.4.

**Mixture.** 30,000 strips of every shard of 200,000 (15 %), chosen at
random, are replaced by metal strips: 180,000 metal strips over the 6
shards, each of the 22,355 used 8 times per epoch on average (16 over the 2 epochs). The other strips, their
order and the epoch size are those of the Haller-2 reader's mixture.

## 4. Fine-tuning

```bash
python -m haller.train work-metal/haller-2.1-reader.npz work-metal/haller-2.1-reader_train_0*.npz \
    --eval work-metal/eval.npz --epochs 2 --seed 2 --eval-processes 1 \
    --space --channels 24 48 96 --hidden 192 --init recipes/haller-2-reader/data/haller-2-reader-float.npz \
    --lr 1e-4 --freeze-bn
```

The recipe of the Haller-2 reader's own fine-tuning: one-cycle schedule with
a maximum rate of 1e-4 over 2 epochs, batch normalization kept in evaluation
mode, seed 2. It writes the float weights (batch normalization folded) and
the per-epoch score on the simulated evaluation strips (published run:
91.82 % after epoch 1, 91.90 % after epoch 2). Like every training of the
reader, it is not bit-reproducible (cuDNN and the CTC loss on CUDA are not
deterministic): a run gives a network of the same level, not the same
weights.

## 5. Quantization and export

```bash
python -m haller.quantize work-metal/haller-2.1-reader.npz work-metal/haller-2.1-reader_train_00.npz \
    haller-2-reader.npz --count 3000 --seed 1
```

The activation ranges are calibrated on 3,000 strips of the first shard of
the metal mixture (seed 1), as `haller.mix` does for every reader. To
rebuild the published int16 file exactly from the published float weights,
take the ranges stored in the published file:

```bash
python -m haller.quantize $R/data/haller-2.1-reader-float.npz work-metal/haller-2.1-reader_train_00.npz \
    haller-2-reader.npz --count 3000 --seed 1 --ranges PUBLISHED/haller-2-reader.npz
```

`PUBLISHED/haller-2-reader.npz` is the int16 reader of the `haller-2.1`
release (SHA-256
`1ad36b91d247bc4677e9a94ccbb87ebd0c811e114f1154a8aa87903106f5924d`).
Checked: the command gives that file bit for bit. Calibrated again on another
processor and PyTorch build, without `--ranges`, the ranges move by less than
0.01 % and some biases of the int16 file change: use `--ranges` to get the
published bits.

Then pack it with the detector of Haller-2 (`haller-2-detector.npz`,
attached to the `haller-2.1` release), as in
[the reader recipe](../haller-2-reader/README.md#export-to-the-engine):

```bash
PYTHONPATH=$NEW python -m seedsigner.helpers.haller.bench pack haller-2-detector.npz haller-2-reader.npz \
    ../seedsigner-current/src/seedsigner/resources/haller/haller-weights.json haller-2.bin
```

With the published `haller-2-detector.npz` (unchanged since `haller-2`) and
reader, this gives the published `haller-2.bin` bit for bit.

## Results

A second run of this recipe from step 2 (plates rendered again on another
machine, one fine-tuning) against the published reader, same benches:

| Measure | This recipe, second run | Published |
|---|---:|---:|
| Strips cut / kept by the filter | 31,878 / 22,360 | 31,882 / 22,355 |
| Simulated evaluation strips (`eval.npz` of the reader recipe), epoch 1 / 2 | 91.73 / 92.06 % | 91.82 / 91.90 % |
| 96 held-out rendered plates (`--seed 42999`), seed words read | 90.2 % | 89.8 % (Haller-2: 73.2 %) |
| Full reading of 1,962 pages (98 test photos, 146 tuning photos, 1,718 simulated pages): exact seeds | 1,417 | 1,418 (Haller-2: 1,417) |
| Same: wrong verified | 0 | 0 |

The new renders differ from those used to train the published reader by the
noise of the path tracer, so the strips differ a little. Given those renders
(not distributed), steps 3 and 5 give the files of the published reader bit
for bit.

### Check anyone can run

The held-out plates use seeds that are published here: render them (step 2,
`test`), cut their strips and evaluate an int16 reader on them:

From the root of this repository, with `W` and `NEW` as in steps 2 and 3:

```bash
PYTHONPATH=$NEW python -m haller.metal strips $W/test metal-test.npz --seed 5
python -m haller.evaluate haller-2-reader.npz metal-test.npz
```

`haller.evaluate` counts the strips labelled with a full BIP39 word (589 of
1,330 in the second run).
