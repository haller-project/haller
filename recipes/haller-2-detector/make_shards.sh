#!/bin/bash
# Generates shards of the Haller-2 detector training data with generator/. One shard = 1,000 pages: x (N, 384, 288)
# uint8, y (N, 192, 144, 12), yc (N, 192, 144, 6) in <shard>.npz, the variety log (<shard>.npz.variety.jsonl),
# the audit log (<shard>.npz.audit.log) and the per-page metadata (<shard>.meta.json, removed from the .npz).
#
#   bash make_shards.sh PROCESSES TYPE:FIRST:LAST [TYPE:FIRST:LAST ...]
#
# Types (shard i uses the seed given below; the same seeds reproduce the published shards):
#   sim-general     simulated pages, general mix (data/mixes/general.json), check code on 15 % of the lists,
#                   reassigned and reliable targets, dense printed forms on 10 % of the lists; seed 230000 + i
#   sim-validation  same as sim-general, validation shards; seed 239999 + i
#   sim-cards       same with the card mix (data/mixes/cards.json) and the printed text of the templates cropped
#                   with the card; seed 280000 + i. These shards were generated with the raqm text layout of Pillow:
#                   HALLER_TEXT_LAYOUT=raqm is set for this type (Pillow built with libraqm is required to reproduce
#                   them bit for bit)
#   sim-layouts     same as sim-general with cropped printed text and the layout modes of page_mix.py (rows without
#                   numbers, tight columns, raised line spacing, zoom, spaced capitals); seed 410000 + i
#   photo-supports  handwriting composed on annotated photos of blank papers (compose.py), training supports only;
#                   seed 270000 + i
#   photo-cards     same on annotated photos of card variants; seed 271000 + i
#                   Training entries: the published inputs (haller-2-detector-inputs, public names, an order.txt in
#                   each annot directory) and the lists data/photo_supports_train.txt and data/photo_cards_train.txt.
#   letter-boxes    pages "letters in boxes" written with isolated letters of real hands (letter_boxes.py, subset
#                   "train"), then converted to a shard (letter_boxes_shard.py); seed 5376000 + i. Pages listed in
#                   <work>/removed.json (visual check) are left out of the shard. No variety log.
#
# Environment:
#   PY                      Python interpreter (default python3)
#   OUT                     output directory (default ./shards); an existing shard is not generated again
#   HALLER_FONTS            directory of the handwriting fonts (.ttf, .otf)
#   HALLER_EMNIST           EMNIST byclass export emnist_train.npz {x, y}
#   HALLER_CARD_TEMPLATES   card templates: cases.json and printed.json (copies of data/card_templates/), png/ (rebuilt
#                           by fetch_card_templates.py, see its usage)
#   HALLER_PRINT_FONTS      system fonts (dejavu/, liberation/, noto/), default /usr/share/fonts/truetype
#   HALLER_TEXT_LAYOUT      text layout of Pillow, basic (default) or raqm; forced to raqm for sim-cards
#   PAGES_WORD_BANK         word bank of real hands (word_bank.py) for the sim-* types
#   PHOTO_INPUTS            published inputs (haller-2-detector-inputs); sets the four variables below by default
#   SUPPORTS_ANNOT, SUPPORTS_PHOTOS            annotations and photos of blank papers (photo-supports), default
#                                              $PHOTO_INPUTS/supports/{annot,photos}
#   CARD_PHOTOS_ANNOT, CARD_PHOTOS             annotations and photos of card variants (photo-cards), default
#                                              $PHOTO_INPUTS/card-variants/{annot,photos}
#   LETTER_BOXES_HANDS_TRAIN, LETTER_BOXES_TEMPLATES, LETTER_BOXES_EXCLUDED_GLYPHS, LETTER_BOXES_PROC  (letter-boxes)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GEN=$HERE/generator
PY=${PY:-python3}
OUT=${OUT:-$PWD/shards}
mkdir -p "$OUT"
if [ -n "${PHOTO_INPUTS:-}" ]; then
  SUPPORTS_ANNOT=${SUPPORTS_ANNOT:-$PHOTO_INPUTS/supports/annot}; SUPPORTS_PHOTOS=${SUPPORTS_PHOTOS:-$PHOTO_INPUTS/supports/photos}
  CARD_PHOTOS_ANNOT=${CARD_PHOTOS_ANNOT:-$PHOTO_INPUTS/card-variants/annot}
  CARD_PHOTOS=${CARD_PHOTOS:-$PHOTO_INPUTS/card-variants/photos}
fi
DATA=$HERE/data
export GEN PY OUT DATA SUPPORTS_ANNOT SUPPORTS_PHOTOS CARD_PHOTOS_ANNOT CARD_PHOTOS
P=$1; shift
train_codes() {   # $1 annotation directory (published inputs), $2 list of the training entries under public names
  "$PY" -c "
import os, sys
d, lst = sys.argv[1], sys.argv[2]
if not os.path.exists(os.path.join(d, 'order.txt')):
    sys.exit(d + ': not a directory of the published inputs (no order.txt)')
names = open(lst).read().split()
missing = [n for n in names if not os.path.exists(os.path.join(d, n + '.json'))]
if missing:
    sys.exit('missing annotations: ' + ' '.join(missing))
print(','.join(names))" "$1" "$2"
}
export -f train_codes
for spec in "$@"; do
  IFS=: read type a b <<< "$spec"
  for i in $(seq "$a" "$b"); do echo "$type $i"; done
done | xargs -P "$P" -L 1 bash -c '
  type=$0; i=$1; out=$OUT/$type$i.npz
  test -f "$out" && exit 0
  PASS="HOME=$HOME PATH=$PATH OMP_NUM_THREADS=1"
  for v in HALLER_FONTS HALLER_EMNIST HALLER_CARD_TEMPLATES HALLER_PRINT_FONTS HALLER_TEXT_LAYOUT PAGES_WORD_BANK \
           LETTER_BOXES_HANDS_TRAIN LETTER_BOXES_TEMPLATES LETTER_BOXES_EXCLUDED_GLYPHS; do
    [ -n "${!v:-}" ] && PASS="$PASS $v=${!v}"
  done
  E="env -i $PASS"
  MIX="PAGES_HALLER2=1 PAGES_REAL_STATS=1 PAGES_ALTERED_WORDS=0.3 PAGES_TRACED_NUMBERS=0.6 PAGES_TIGHT_LISTS=0.4 PAGES_FIXED_NUMBER_BOXES=1 PAGES_NUMBER_BADGES=0.4 PAGES_CHECK_CODE=0.15 PAGES_REASSIGNED_TARGETS=1 PAGES_RELIABLE_TARGETS=1 PAGES_PRINTED_FORMS=0.1"
  PHOTO="PAGES_EXTRAS=1 PAGES_REASSIGNED_TARGETS=1 PAGES_RELIABLE_TARGETS=1"
  cd "$GEN"
  case $type in
    sim-general|sim-validation)
      m=$GEN/data/mixes/general.json; cp $m $OUT/$type$i.mix.json
      g=$((230000 + i)); [ $type = sim-validation ] && g=$((239999 + i))
      $E $MIX PAGES_MIX=$m nice "$PY" pages.py train $out.tmp.npz 1000 $g || exit 1;;
    sim-cards)
      m=$GEN/data/mixes/cards.json; cp $m $OUT/$type$i.mix.json
      $E $MIX PAGES_MIX=$m PAGES_CROPPED_PRINTED_TEXT=1 HALLER_TEXT_LAYOUT=raqm nice "$PY" pages.py train $out.tmp.npz 1000 $((280000 + i)) || exit 1;;
    sim-layouts)
      m=$GEN/data/mixes/general.json; cp $m $OUT/$type$i.mix.json
      $E $MIX PAGES_MIX=$m PAGES_CROPPED_PRINTED_TEXT=1 PAGES_ROWS_MODE=0.18 PAGES_TIGHT_COLUMNS_MODE=0.4 PAGES_LINE_SPACING_MODE=0.2 PAGES_LINE_SPACING_MAX=0.75 PAGES_ZOOM_MODE=0.35 PAGES_SPACED_MODE=0.1 PAGES_SPACED_FINGERPRINT=0.5 PAGES_SPACED_HEADER=0.3 nice "$PY" pages.py train $out.tmp.npz 1000 $((410000 + i)) || exit 1;;
    photo-supports)
      $E $PHOTO nice "$PY" compose.py shard "$SUPPORTS_ANNOT" "$SUPPORTS_PHOTOS" $out.tmp.npz 1000 $((270000 + i)) --codes $(train_codes "$SUPPORTS_ANNOT" $DATA/photo_supports_train.txt) || exit 1;;
    photo-cards)
      $E $PHOTO nice "$PY" compose.py shard "$CARD_PHOTOS_ANNOT" "$CARD_PHOTOS" $out.tmp.npz 1000 $((271000 + i)) --codes $(train_codes "$CARD_PHOTOS_ANNOT" $DATA/photo_cards_train.txt) || exit 1;;
    letter-boxes)
      w=$OUT/$type$i.pages
      [ -f $w/ground_truth.json ] || $E nice "$PY" letter_boxes.py $w train 1000 $((5376000 + i)) --proc ${LETTER_BOXES_PROC:-1} || exit 1
      $E nice "$PY" letter_boxes_shard.py $w $out || exit 1
      echo "$(date +%T) $type$i DONE" >> $OUT/gen.log
      exit 0;;
    *) echo "unknown type $type" >&2; exit 1;;
  esac
  mv $out.tmp.npz.variety.jsonl $out.variety.jsonl
  # audit; pages outside the zero-tolerance ranges removed (variety.filter), new audit
  cp $out.variety.jsonl $out.tmp.npz.variety.jsonl
  nice "$PY" -m variety.audit $out.tmp.npz --no-sheets > /dev/null 2>&1
  if grep -q "\"severity\": \"blocking\"" $out.tmp.npz.audit.json 2>/dev/null; then
    nice "$PY" -m variety.filter $out.tmp.npz >> $OUT/filter.log 2>&1
    cp $out.tmp.npz.variety.jsonl $out.variety.jsonl
  fi
  rm -rf $out.tmp.npz.audit.json $out.tmp.npz.audit.md $out.tmp.npz.audit $out.tmp.raw.npz $out.tmp.raw.npz.variety.jsonl $out.tmp.npz.variety.jsonl
  # per-page metadata stored apart (the shard keeps x, y and yc only), then final shard
  "$PY" -c "
import json, sys, numpy as np
d = np.load(sys.argv[1])
json.dump(json.loads(str(d[\"meta\"])) if \"meta\" in d.files else [], open(sys.argv[2], \"w\"))
np.savez_compressed(sys.argv[3], x=d[\"x\"], y=d[\"y\"], **({\"yc\": d[\"yc\"]} if \"yc\" in d.files else {}))" $out.tmp.npz $OUT/$type$i.meta.json $out.tmp2.npz && rm $out.tmp.npz && mv $out.tmp2.npz $out
  nice "$PY" -m variety.audit $out --no-sheets > $out.audit.log 2>&1
  echo "$(date +%T) $type$i DONE $(grep -o "Status: [a-z]*" $out.audit.log | head -1)" >> $OUT/gen.log'
