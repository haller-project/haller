#!/bin/sh
# Small end-to-end example of the real-dice recipe: fetch Blender and the assets, draw a few scenes, render them,
# run the camera chain and the filter.
#
#   sh recipes/real-dice/run_example.sh WORK [COUNT] [DEVICE]
#
# WORK receives blender/, assets/ and example/ (scene set). COUNT scenes (default 4), seed 11. DEVICE is the
# Cycles device: OPTIX (default), CUDA, HIP, METAL, ONEAPI or CPU. Set PYTHON to the interpreter that has the
# packages of requirements-lock.txt, BLENDER to an installed Blender 5.2.3 to skip its download, and EXTRA to add
# options to make_scenes.py (for instance EXTRA="--samples 256 --adaptive 0.02" for a cleaner render, or
# EXTRA="--model none" for the wider mix).
# The filter runs with the thresholds of the default model (README, step 5).
set -eu
WORK=$1; COUNT=${2:-4}; DEVICE=${3:-OPTIX}
PY=${PYTHON:-python3}
R=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"
if [ -z "${BLENDER:-}" ]; then
    BLENDER=$("$PY" "$R/fetch_blender.py" "$WORK/blender" | tail -n 1)
fi
"$PY" "$R/fetch_assets.py" "$WORK/assets"
"$PY" "$R/generator/make_scenes.py" "$WORK/example" --assets "$WORK/assets" --seed 11 --count "$COUNT" ${EXTRA:-}
for b in "$WORK"/example/batches/b*.json; do
    "$BLENDER" -b --factory-startup -P "$R/generator/scene_dice.py" -- "$b" --assets "$WORK/assets" --device "$DEVICE"
done
"$PY" "$R/generator/post_dice.py" "$WORK/example/scenes"
"$PY" "$R/generator/contrast_check.py" "$WORK/example/scenes" --ring-pct 75 --bg-min 20 --out "$WORK/example/filter.json"
