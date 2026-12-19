# Real dice: synthetic photos of thrown six-sided dice

This recipe generates synthetic photos of real six-sided dice thrown on a table
and photographed from above by a signing-device camera, with the value of every
die. I use these images to train and test a model that reads dice rolls from a
camera still, so that rolls for a seed do not have to be written down. The
images are made in Blender: each die is modelled, laid on the table (or thrown
with a rigid-body simulation in the wider mix), lit and rendered, then passed
through a camera model.

The default model is `config/usage.json`. It covers the use I target: generic
opaque dice that people already own, with painted pips that contrast strongly
with the body, gathered near the centre of the frame, 1 to 12 dice per photo
(mostly 5 or 6). Most views are taken from nearly straight above; a minority
are slightly oblique, some framings are tight with dice at the image edges,
and some scenes have small distractors (tokens, cards, pipless cubes, pawns)
at the frame edges or among the dice, never touching them. Many scenes mix
several kinds of dice (colour, pip colour, size, marbled, glossy or smoky dark
bodies). Every die lies flat with a uniform top value and a random rotation,
in a group whose size grows with the number of dice; some dice touch their
neighbours. The contrast rules (pips against body, body against the surface)
are applied when the scenes are drawn, so nearly every rendered scene is
usable. The model keys and their exact shares are in that file;
`generator/make_scenes.py` (`DEFAULTS`) documents every key. A wider mix
(translucent, wood and metal dice, dice trays, thrown dice that can lean,
everyday objects around the dice) is available with `--model none` or a model
file of your own.

Examples made by this recipe (seed 11, scenes 0, 2 and 3 of `run_example.sh`, default model,
GPU render, reduced to 648 x 486). The default model changes as I refine it, so a
run made today can differ in detail from these images.

| Colour photo (Pi camera scene) | The same scene as the SeedSigner camera captures it |
|---|---|
| ![10 white dice on a dark wooden table, colour photo](examples/scene-000002.png) | ![the same 10 dice, grayscale camera capture](examples/scene-000002-capture.png) |

| A mixed throw of black and white dice, tight framing (Pi camera scene) | 2 black dice, phone camera scene |
|---|---|
| ![11 black and white dice on a beige cloth, some at the image edge](examples/scene-000003.png) | ![2 black dice with white pips on a light surface](examples/scene-000000.png) |

Labels of these scenes: `sequence` 5 1 5 4 5 3 3 4 5 3 (scene 2),
3 6 1 4 2 3 6 4 4 5 1 (scene 3) and 2 4 (scene 0).

## What one scene gives

For a scene id `000123`, in `OUTDIR/scenes/`:

| File | Content |
|---|---|
| `000123.jpg` | colour photo at render resolution (1296 x 972 by default) |
| `000123.pi.jpg` | grayscale capture of the SeedSigner camera, 2592 x 1944 (scenes drawn with the Pi camera only) |
| `000123.det.png` | the capture fitted into 384 x 288 (BOX filter), the input size of the Haller detector |
| `000123.truth.json` | labels (below) |
| `000123.json` | scene description as rendered (dice styles, throw, surface, light, camera) |

About 85 % of the scenes use the Pi camera model (OV5647 module, 3.6 mm lens)
and 15 % a phone camera (about 30 mm equivalent lens, depth of field, phone-like
processing). Phone scenes have no `.pi.jpg`; their `.det.png` is made from the
colour photo.

### Labels (`.truth.json`)

Coordinates are pixels of the capture: the `.pi.jpg` for Pi scenes, the `.jpg`
for phone scenes (`capture` gives its size).

Per scene:
- `sequence`: the die values in reading order;
- `order_rule`: the reading order, which uses positions only, never values:
  rows from top to bottom by the y of the top-face centre (a die joins the
  current row when its y is within 0.6 median die heights of the row's mean y),
  left to right within a row;
- `capture`, `render_res`, `camera` (model, focal length, distance, elevation),
  `isp` (exposure, white balance, noise and other parameters of the camera
  chain), `pi_level` (good, median or poor Pi capture), `frames`, `at_rest`.

Per die (`dice`, in creation order; `order` is the rank in `sequence`):
- `value` (1-6) of the face that points up, `second_value` (the next face
  up), `tilt_deg` (tilt of the top face), `cocked` (tilt above 8 degrees);
- `top_corners` (4 points) and `top_centre` of the top face, `box` and `hull`
  of the whole die, `vis_box` of its visible pixels;
- `visible_frac` and `top_visible_frac` (share of the die and of its top face
  not hidden by another die), `in_frame`, `visible_px`;
- `pos_mm` (position on the table), `depth_mm` (distance to the camera).

## Contents

| Path | Role |
|---|---|
| `fetch_blender.py` | Blender 5.2.3 for Linux from blender.org, checked by SHA-256 |
| `fetch_assets.py`, `data/assets.tsv`, `data/texture_sizes.json` | Poly Haven HDRIs, textures and models (URL and SHA-256 of every file), real texture sizes |
| `config/usage.json` | default model: top-down views of generic high-contrast dice, including marbled, glossy and smoky dark dice, some tight framings with dice at the image edges, some slightly oblique views, and distractors (numbered tokens, cards, pipless cubes, pawns) at the frame edges or among the dice, never touching them |
| `generator/make_scenes.py` | draws the scenes from a seed (dice, throw, surface, light, camera); `DEFAULTS` lists every model key |
| `generator/scene_dice.py` | Blender script: builds the dice, places them (runs the throw in the wider mix), renders the image and the object mask |
| `generator/post_dice.py`, `generator/isp_ops.py`, `generator/camera/` | camera chain and labels |
| `generator/contrast_check.py` | filter of the default model: drops scenes with faint pips, dice on a background of the same tone, a die away from the group, or a tilted die |
| `generator/qa_montage.py` | one tile per die with its label, to check labels by eye |
| `run_example.sh` | the whole chain on a few scenes |
| `requirements-lock.txt` | Python packages outside Blender |

## Requirements

- Blender 5.2.3 (`fetch_blender.py` on Linux x86-64; from blender.org
  elsewhere). Another version changes the images and can change the
  rigid-body simulation.
- A GPU supported by Cycles is recommended (OptiX, CUDA, HIP, Metal or oneAPI).
  The CPU works too (`--device CPU`) and is much slower.
- Python 3.12 with the packages of `requirements-lock.txt` (numpy, scipy,
  Pillow, OpenEXR), for example with uv:
  `uv venv --python 3.12 .venv-dice && uv pip install --python .venv-dice -r recipes/real-dice/requirements-lock.txt`.
- Disk: about 0.45 GB of assets (0.4 GB without the optional models), and per
  scene about 0.75 MB of outputs, plus the EXR render (a few MB) until it is
  post-processed.
- Memory: one Blender process rendering the default scenes on the CPU peaked
  at 1.4 GB of host memory in my runs. The scenes are small (a few dice, 2k
  or 4k textures, one 2k HDRI); I have not measured the minimum GPU memory.

Run the commands from the root of this repository.

## Quick example

```bash
sh recipes/real-dice/run_example.sh work 4 OPTIX      # or CUDA, HIP, METAL, ONEAPI, CPU
```

`run_example.sh` downloads Blender (or uses `$BLENDER`), the assets, draws 4
scenes with seed 11, renders them, runs the camera chain and the filter. The
outputs are in `work/example/scenes/`, the filter report in
`work/example/filter.json`.

## Step by step

1. **Assets.** `python recipes/real-dice/fetch_assets.py ASSETS [--props]`.
   `--props` adds the glTF models of everyday objects (tools, books, cups…),
   used only by models that put objects near the dice. The scenes depend on the
   list of textures in `ASSETS/tex`, so keep the folder as the script writes it.
2. **Scenes.** `python recipes/real-dice/generator/make_scenes.py OUTDIR --assets ASSETS --seed N --count K`
   writes `OUTDIR/batches/b000.json`, `b001.json`… (25 scenes each by default)
   and `OUTDIR/recipe.json`. Options: `--model FILE` (default
   `config/usage.json`; `none` for the wider mix of `DEFAULTS`), `--start`
   (first scene index), `--res`, `--camera pi|phone|mix`, `--samples` and
   `--adaptive` (Cycles samples and adaptive threshold; the default model sets
   32 and 0.05, `DEFAULTS` 256 and 0.02; 32 and 0.05 render much faster with
   the denoiser still on, at the cost of more noise before denoising). Scene `i` of seed `N` is the same whatever
   `--count`, `--start` and `--batch`, so large sets can be split across
   machines by index range.
3. **Render.** For each batch:
   `blender -b --factory-startup -P recipes/real-dice/generator/scene_dice.py -- OUTDIR/batches/b000.json --assets ASSETS --device OPTIX`.
   Paths in the batches are relative to `ASSETS` and `OUTDIR`, so batches can
   be rendered on another machine that has its own copy of the assets. A scene
   already rendered is skipped (`--overwrite` to redo it). `--lock FILE` holds
   an exclusive lock on FILE during each render, so that several Blender
   processes can share one GPU and build their scenes in parallel. Each scene
   gives an EXR image, an EXR object mask and the scene JSON.
4. **Camera chain and labels.**
   `python recipes/real-dice/generator/post_dice.py OUTDIR/scenes --workers 4`
   writes the photos and `.truth.json`, and deletes the EXR files (`--keep-exr`
   keeps them). Its random draws are seeded by the scene id.
5. **Filter.** `python recipes/real-dice/generator/contrast_check.py OUTDIR/scenes --ring-pct 75 --bg-min 20 --out filter.json`
   marks every scene `ok` or not. A scene passes when, for every die whose top
   face is in frame and visible, the pips differ from the body by at least 70
   gray levels and the body from the background by at least 20 (background
   taken at the 75th percentile of its ring, so a light surface under a dark
   die is not underestimated), no die rests
   more than 3.5 die sizes from its nearest neighbour (3 dice or more), and no
   die is tilted by more than 5 degrees. The background is measured in a ring
   around the die, other dice left out. With the default model, which draws
   the scenes under these rules, about 89 scenes in 100 pass (the
   failures are mostly marbled or smoky dark dice whose lighter body comes close to
   the pips); the filter is a safety net. The filter does not delete anything: use the report to
   select the scenes.
6. **Check by eye.** `python recipes/real-dice/generator/qa_montage.py montage.jpg OUTDIR/scenes/000000 OUTDIR/scenes/000001 --jpg`
   draws one tile per die with its label.

## Reproducibility

- `make_scenes.py` is deterministic: the same seed, model and assets give the
  same batches on any machine.
- The default model places the dice directly (no simulation): values and
  positions are fixed by `make_scenes.py`. With the wider mix, the rigid-body
  simulation runs in Blender; with the same Blender version and device type, a
  scene gives the same dice values and positions. The images depend on the device and the denoiser: on the CPU,
  Cycles uses OpenImageDenoise instead of the OptiX denoiser, so the pixels
  differ slightly from a GPU render.
- `post_dice.py` is deterministic for a given render.

## The camera model

The Pi captures go through a model of the SeedSigner camera
(`generator/camera/`): the colour photo is brought to the 2592 x 1944 still,
converted to gray, blurred by a defocus disk to the blur measured on real
SeedSigner stills (three levels: good, median, poor), given sensor noise to the
measured level and saved as JPEG quality 85, as the camera returns it. The
measured levels are in `camera-model.json`; the stills they were measured on are
not part of this repository. Phone scenes use a phone-like processing instead
(exposure, white balance, noise and denoising, local tone mapping, sharpening,
JPEG).

## Licences

- Code and configuration: the licence of this repository (MIT).
- Poly Haven assets (HDRIs, textures, models): CC0, downloaded from Poly Haven
  by `fetch_assets.py`, not redistributed here. The full list with URLs is
  `data/assets.tsv`.
- Blender: GPL, downloaded from blender.org by `fetch_blender.py`, not
  redistributed here.
- Generated images and labels: yours to use; they contain no third-party
  content other than renderings of the CC0 assets.

## Known limits

- Pip dice only, Western layout (opposite faces sum to 7). No numeral dice,
  no other die shapes.
- The default model excludes dice with low contrast between pips and body,
  translucent dice, and engraved pips without paint. These are common in real
  sets but out of the scope I target.
- To keep every die clear of its surface, light dice go on dark or mid
  surfaces and dark dice on light ones; a throw that mixes white and black dice
  gets a mid-tone surface that both clear.
- The auto exposure is capped on the dice (subject metering), so white and red
  dice do not clip; specular highlights may still clip, as on a real camera.
- The scenes are made to look real, not proven equivalent to real photos: a
  recognition model trained only on them still makes more errors on real
  photos than on synthetic ones. Test on real photos before relying on a model.
- In the wider mix, the physics settles most throws, but a die can rarely end
  leaning on another (`cocked`); the filter drops those scenes. The default
  model places every die flat.
