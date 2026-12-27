#!/bin/bash
# finish.sh PACK WORK EVERY_COLLISIONS : the last repairs, each taken back where it makes a hand enter something (used by every.sh)
. "$(dirname "$0")/env.sh"; cd "$HERE"
$PY finish.py "$1" || exit 1
for i in 1 2 3 4; do ./collide.sh "$1" "$2" && $PY finish.py check "$1" "$2/measure.json" "$3" && break; done
rm -rf "$1/before-jumps" "$1/before-contact" "$1/before-arms"
