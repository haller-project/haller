# Metal plates: synthetic photos of stamped seed plates

This recipe renders photos of hand-stamped metal seed backup plates, with
the position of every stamped letter. I use it to make training and test
data for reading BIP39 words stamped into steel or titanium. The scenes are
physically based: a height field of each punch impression, a Blender Cycles
render of the plate on a table under indoor light, then a phone camera
pipeline and, by default, a model of the SeedSigner camera.

The seeds are random BIP39 test seeds. Never put funds on them.

This is an experiment, and I change it often. The default settings are the
best ones I have so far, not a finished model of real plates (see
[Known limits](#known-limits)).

Examples made by this recipe with the default settings (`--seed 4242`, scenes 0 to 3, GPU render), as the
SeedSigner camera sees them. The default model changes as I refine it, so a run made today can differ in
detail from these images:

![Four generated plates](examples/seedsigner.png)

The colour phone photo of the same scenes, before the SeedSigner camera
model:

![The same scenes in colour](examples/phone.png)

## What it generates

For each scene:

- a random valid BIP39 test seed of 12 or 24 words, stamped in full or as
  4-letter prefixes, with word numbers;
- a plate: size, thickness, corner radius, holes, punch font, letter size
  (2.5 to 5 mm), hand spacing and alignment (letter gap within a word, row
  pitch), per-letter depth, tilt, rotation and double strikes, groove width,
  burrs and dents, scratches, grime, dust, fingerprints, optional marker
  paint in the grooves; optional laser-marked template plates (cell boxes,
  printed word numbers and rules, maker's labels);
- a scene: metal finish (brushed, milled, bead-blasted, titanium,
  aluminium), table texture, HDRI room light, soft diffuse light, optional
  lamp, window or glare, glints on glossy groove walls, exposure (with an
  extra shift for seed-word plates), camera pose and focus;
- the render, then the phone camera pipeline: chromatic aberration,
  vignetting, lens blur, hand shake, sensor noise, white balance, denoising,
  tone mapping, sharpening, JPEG;
- in the default mode, the SeedSigner camera: grayscale, 2592 px on the
  long side, the blur and noise measured on real SeedSigner captures (three
  levels: good, median, poor), JPEG quality 85.

## Other layouts

Seed backups also come as sticks or tags (one word each) and as two plates
side by side. A model key selects these: `"layout": {"kind": "sticks"}`,
`"tags"` or `"pair"`, set in the `model` object of a copy of
`config/default.json` given with `--config`. Sticks and tags have a hole, a
word number, sometimes a number punched from the back that shows mirrored, a
maker's mark on an extra piece, and some pieces upside down. Each stamp in
`plate.json` has a kind: `word` (the only one to use for word boxes), `num`,
`mirror`, `brand` or `turned` (upside down). The camera frames these so that
the capital height is 4 to 9 px once the photo is scaled to 288 x 384. A wide
plate, with letters spread over a long field, is the normal layout with
`"word_gap": {"gap": [0.6, 2.2], "jitter_mul": 0.15}`.

## Contents

| Path | Role |
|---|---|
| `generate.py` | the run: plate, scene, render, camera, labels |
| `plate_gen.py` | plate model (numpy): height field, detail maps, letter boxes |
| `layouts.py` | sticks, tags and pairs of plates |
| `scene.py` | Blender scene and Cycles render (run inside Blender) |
| `post.py` | phone camera pipeline on the linear render |
| `camera/` | SeedSigner camera model (`model.py`, `measure.py`, `camera-model.json`) |
| `config/default.json` | default settings and model keys |
| `fetch_assets.py`, `data/assets.json` | fonts, HDRIs, textures, models and Blender, by URL and SHA-256 |
| `pack.py` | packs a run into one `.npz` |
| `contact_sheet.py` | contact sheet of images |
| `requirements-lock.txt` | Python packages |
| `examples/` | images made by this recipe |

The BIP39 word list is read from `data/bip39_english.txt` of this
repository.

## Requirements

- Python 3.14 with the packages of `requirements-lock.txt` (numpy, Pillow,
  SciPy, scikit-image).
- Blender 5.2.3 (`fetch_assets.py blender` downloads the Linux x64 build
  from blender.org and checks it). Blender brings its own Python; nothing
  is installed into it. Another Blender version may change the renders.
- A GPU supported by Cycles is strongly advised (OptiX, CUDA, HIP, oneAPI or
  Metal). CPU rendering works (`--device CPU`) and is useful for a smoke
  test, but is slow at full resolution.
- Memory: the plate model needs up to about 3 GB of RAM for the largest
  plates; Blender needs up to about 6 GB of RAM (10 GB for the largest
  plates) and about 2 GB of GPU memory at 64 samples.
- Disk: about 140 MB for the default assets (twice that with the
  downloaded originals kept in `.download`), 1 GB for Blender unpacked
  (plus its 370 MB archive), a few MB per finished scene, and about 250 MB
  more per scene while it renders (plate maps and the linear render,
  deleted at the end unless `--keep`).

```bash
uv venv --python 3.14 .venv
VIRTUAL_ENV=.venv uv pip install -r recipes/metal-plates/requirements-lock.txt
```

## Step 1: assets

```bash
M=recipes/metal-plates
export W=$PWD/work; mkdir -p $W
.venv/bin/python $M/fetch_assets.py all $W/assets $W/fonts     # fonts, 15 HDRIs, 5 table textures
.venv/bin/python $M/fetch_assets.py blender $W                 # Blender 5.2.3
```

Every file is checked by SHA-256 against `data/assets.json`. Like the other
recipes, `--mirror DIR` (or `HALLER_SOURCES_MIRROR`) reads the files from a
local copy and `--offline` forbids downloads. `textures --all` fetches the
27 table textures of the scene sampler; the default model renders only 5
of them. `props` fetches 34 tabletop models that the default model does not
use.

## Step 2: generate

```bash
.venv/bin/python $M/generate.py $W/run --assets $W/assets --fonts $W/fonts \
    --blender $W/blender-5.2.3-linux-x64/blender --n 100 --seed 1 --device OPTIX
```

- `--seed S`: scene k draws from `default_rng([S, k])`. A scene does not
  depend on the other scenes, so `--start` and `--n` split one run into
  shards on several machines and give the same scenes.
- `--entropy`: `seeded` (default) derives the test seed of scene k from
  `--seed` and k, so a run is reproducible; `random` takes it from
  `os.urandom`; a file gives one hex entropy per scene index.
- `--config FILE`: settings and model keys (below). `--samples N`
  overrides the Cycles samples.
- `--device`: `OPTIX` (default), `CUDA`, `HIP`, `ONEAPI`, `METAL` or `CPU`.
- `--res-scale X`: smaller renders, for a smoke test only.
- `--plates-only`: stop before the render (plates and scene files only).

A quick check on a machine without a GPU (low resolution and few samples,
so the images are noisy):

```bash
.venv/bin/python $M/generate.py $W/smoke --assets $W/assets --fonts $W/fonts \
    --blender $W/blender-5.2.3-linux-x64/blender --n 2 --seed 7 \
    --device CPU --threads 4 --samples 8 --res-scale 0.25
```

Then, optionally:

```bash
.venv/bin/python $M/pack.py $W/run $W/metal-plates.npz
.venv/bin/python $M/contact_sheet.py $W/sheet.png 4 2400 $W/run/k0*/img_ss.png
```

## Settings

`config/default.json`:

| Key | Default | Meaning |
|---|---|---|
| `mode` | `seedsigner` | `seedsigner`: SeedSigner framing (OV5647 sensor, 3.6 mm lens, portrait 1944 x 2592, whole plate filling 70-97 % of the frame width (cut by the frame edge in 4 % of scenes), near face-on) then the SeedSigner camera model; `phone`: hand-held phone photo, 2016 x 1512; `closeup`: close framing around a letter or a plate edge |
| `samples` | 64 | Cycles samples (adaptive sampling, no denoiser) |
| `marker_prob` | 0.15 | share of plates with marker paint in the grooves |
| `text_prob` | 0 | share of plates stamped with `HODL` in every slot instead of seed words |
| `camera_level` | `mixed` | SeedSigner camera level: `good`, `median`, `poor`, or `mixed` (1 : 2 : 1) |
| `model` | see file | model keys, below |

Model keys change the plate and the scene. Each optional key draws from
its own random stream, so two configs that differ by one key give twin
scenes (same seed, plate, framing and light) that differ only by that key.
The keys are described where they are read: `plate_gen.py` (`MODEL.get`)
and `generate.py` (`model_scene`, `seedsigner_camera`). The default model is
the `model` object of `config/default.json`; that file is the reference for
its keys and values. In broad terms, it covers:

- framing: the whole plate in the frame in most scenes, near face-on, as a
  SeedSigner user holds it; no objects on or around the plate (no props,
  hands or phone shadow);
- light: soft diffuse light from large sources with no specular hot spot
  (people light their plate well before they scan it), an optional lamp,
  thin glints on the groove walls for a share of plates, bright exposures
  (often clipped faces on seed-word plates);
- plates: hand-stamped plates and, for many full seed-word layouts,
  laser-marked template plates with printed word numbers next to the words;
  fewer tall plates; marker paint on a share of plates; no fingerprints;
- letters: varied depth, tilt and double strikes from letter to letter,
  wide dark grooves, letters of a seed word set close together, light and
  varied letter contrast;
- surfaces: plain cloth, leather or concrete.

## Outputs and labels

`RUN/kNN/` for each scene k:

| File | Content |
|---|---|
| `img_ss.png` | mode `seedsigner`: grayscale image as the SeedSigner camera returns it (1944 x 2592), lossless |
| `img_ss.json` | blur and noise added by the camera model, and its level |
| `img.jpg` | colour phone photo (before the SeedSigner camera model) |
| `label.json` | labels, below |
| `plate.json`, `scene.json`, `post.json` | every parameter of the plate, the scene and the phone pipeline |
| `proj.json` | letter quads and plate outline in pixels of the render |
| `render.log` | Blender log |

`label.json`, all coordinates in pixels of the image it names (x right,
y down):

```jsonc
{
 "image": "img_ss.png", "size": [1944, 2592], "seed": 1, "index": 0,
 "words": ["...", "..."],            // the test seed (BIP39 words)
 "tokens": ["...", "..."],           // what is stamped: full words or 4-letter prefixes (or HODL)
 "variant": "full", "n_words": 24,
 "letters": [{"char": "A", "word": 0, "kind": "word", "quad": [[x, y], [x, y], [x, y], [x, y]]}],
 "plate_outline": [[x, y], ...],    // 200 points, clockwise
 "plate": {"plate_mm": [w, h], "thickness_mm": 1.5, "cap_height_mm": 3.0, "marker": 0.0,
           "commercial": false, "font": "osifont-lgpl3fe.ttf", "base_depth_mm": 0.08},
 "material": "brushed", "camera": {...}, "camera_profile": "median"
}
```

- `letters`: one entry per stamped character, in stamping order; `word` is
  the index of the word (0-based), `kind` is `word` for a letter of the
  word and `num` for a digit of its number. A quad is the box of the punch
  impression (top-left, top-right, bottom-right, bottom-left on the
  plate), projected into the image.
- `plate_outline` follows the rectangle of the plate size; it does not
  follow rounded corners or holes.
- Word numbers laser-printed on commercial plates (`commercial` true) are
  marked on the plate, not stamped: they have no entry in `letters`.
- Letters may fall outside the image when the plate is larger than the
  frame (`plate fill` up to 112 %, in 4 % of scenes): check the quads against `size`.

`pack.py` writes `image` (N x H x W uint8) and `label` (N JSON strings).

## Reproducibility

The plate model, the scene sampling and the camera models are
deterministic for a given seed, config and entropy. The render is
deterministic for a given Blender build and device, up to the noise of the
GPU path tracer: the same scene rendered on another GPU or on the CPU gives
an image with the same content and a different noise pattern.

## Known limits

- This is a realism experiment. In my latest blind comparisons, image
  reviewers still told most renders from real photos of plates at full-image
  scale. The remaining differences they report: surfaces too even, letter
  depth and bevels too regular, smooth light gradients.
- Haller still reads these renders better than real photos of plates
  (a lower character error rate); the gap varies a lot between batches of
  32 plates.
  Whether a reader trained on them does well on real plates is not measured
  yet.
- Only stamped letters are modelled: no engraved, etched or punched-dot
  plates, no tiles, no damage from fire or corrosion tests.
- The SeedSigner camera model reproduces blur and noise only; framing and
  perspective come from the scene.

## Licenses

- Code: MIT, like the repository.
- Blender: GPL-2.0-or-later. It renders the scenes and is not modified.
- HDRIs, textures and models: [Poly Haven](https://polyhaven.com/license),
  CC0. They are downloaded, not redistributed here.
- Fonts: osifont (LGPL-3.0 with font exception; I use the
  `osifont-lgpl3fe.ttf` file), Barlow Condensed, Saira Condensed and
  Share Tech Mono (SIL Open Font License 1.1). They are downloaded with
  their license files, not redistributed here.
- Generated images: I place the images in `examples/` under CC0. Images
  you generate are yours.
