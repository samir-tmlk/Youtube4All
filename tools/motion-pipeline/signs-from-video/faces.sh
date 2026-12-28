#!/bin/bash
# faces.sh EVERY_PACK PACK OUT_PACK WORK : copy the signers' eyebrows, closed eyes, smiles and frowns (after every.sh; see README.md#faces)
# AVATAR=man-a : another avatar of packs/asl-starter/avatars (default woman-b)
set -e; . "$(dirname "$0")/env.sh"; A=${AVATAR:-woman-b}; mkdir -p "$3" "$4/face-$A"; E=$(cd "$1" && pwd); P=$(cd "$2" && pwd); F=$(cd "$3" && pwd); O=$(cd "$4/face-$A" && pwd); cd "$HERE"
G="$REPO/packs/asl-starter/avatars/$A.glb"; [ -f "$G" ] || { echo "no avatar $G"; exit 1; }
$PY -m faces.models
if [ ! -f "$RUN/faces/$A.npz" ] || [ "$G" -nt "$RUN/faces/$A.npz" ]; then  # Once per avatar, about a minute
  $PY -m faces.calibrate make "$O"
  (cd "$REPO/packages/extension" && node scripts/capture-avatar.mjs --signs PLEASE --pack "$O" --avatar "$A" --size 1440x1440 --out "$O/film")
  $PY -m faces.calibrate read "$O" "$A"
fi
for part in "" depth lips; do $PY -m faces.read "$E" $part; done
$PY -m faces.tracks "$E" "$P" "$F" "$A"
