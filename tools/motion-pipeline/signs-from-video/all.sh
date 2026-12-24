#!/bin/bash
# all.sh PACK WORK : measure every video, choose one signer per sign, build the pack, clear collisions (after rest.py and fk.py)
# SKIP=1 starts at the choice of the version, when the videos were measured before.
set -e; . "$(dirname "$0")/env.sh"; mkdir -p "$1" "$2"; P=$(cd "$1" && pwd); O=$(cd "$2" && pwd); cd "$HERE"
if [ -z "$SKIP" ]; then
  $PY measure.py; $PY choose.py; $PY contact.py   # tracking quality, agreement between signers, hands that touch
  $PY face.py; CHEST=1 $PY face.py; $PY front.py  # signs on the head and chest, and which arm is in front
fi
$PY variant.py; $PY pick.py; rm -f "$RUN/pushes.json"; $PY build.py "$P"
./collide.sh "$P" "$O"
for i in 1 2 3 4 5; do
  $PY clear.py "$O/measure.json" && break
  S=$($PY -c "import json;print(','.join(s for s,r in json.load(open('$O/measure.json')).items() if any(r['overlaps'][k]['visible_ms']>0 for k in ('body','hands'))))")
  $PY build.py "$P" "$S"; ./collide.sh "$P" "$O" "$S"
done
