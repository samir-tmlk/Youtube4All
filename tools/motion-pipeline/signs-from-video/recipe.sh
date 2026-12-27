#!/bin/bash
# recipe.sh FILE FINAL_PACK WORK : build the pack of the recipe FILE (after intake.py, rest.py, fk.py and "recipe.py use")
set -e; . "$(dirname "$0")/env.sh"; R=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); mkdir -p "$2" "$3/every"; F=$(cd "$2" && pwd); P=$(cd "$3/every" && pwd); cd "$HERE"
$PY measure.py; $PY every.py "$P"
$PY slot.py "$P" "$F"
$PY recipe.py finish "$R" "$F"
if [ -f "$RUN/lexicon.json" ]; then  # The pack was made with lexicon.py: the same last repairs
  ./collide.sh "$P" "$3/work"; ./finish.sh "$F" "$3/final" "$3/work/measure.json"
fi
$PY fill.py "$F"
