#!/bin/bash
# recipe.sh FILE FINAL_PACK WORK : build the pack of the recipe FILE (after intake.py, rest.py, fk.py and "recipe.py use")
set -e; . "$(dirname "$0")/env.sh"; R=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); mkdir -p "$2" "$3/every"; F=$(cd "$2" && pwd); P=$(cd "$3/every" && pwd); cd "$HERE"
$PY measure.py; $PY every.py "$P"
$PY slot.py "$P" "$F" "$($PY -c "
import json;f=json.load(open('$RUN/final.json'))
print(','.join(f\"{v['key']}@{v['ms']}@{v['from']}\" if v['ms'] != v['natural'] or v['from'] else v['key'] for v in f.values()))")"
$PY recipe.py finish "$R" "$F"; $PY fill.py "$F"
