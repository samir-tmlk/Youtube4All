#!/bin/bash
# shoot.sh PACK OUT SIGNFILE : film signs; ends the capture once its list of videos is written
. "$(dirname "$0")/env.sh"; mkdir -p "$2"; P=$(cd "$1" && pwd); O=$(cd "$2" && pwd); F=$(cd "$(dirname "$3")" && pwd)/$(basename "$3"); rm -f "$O/manifest.json"; cd "$REPO/packages/extension"
node scripts/capture-avatar.mjs --signs "$(paste -sd, "$F")" --pack "$P" --view webcam --out "$O" > "$O.log" 2>&1 & c=$!
for i in $(seq 280); do sleep 1; if [ -f "$O/manifest.json" ]; then sleep 2; kill $c 2>/dev/null; exit 0; fi; kill -0 $c 2>/dev/null || exit 1; done; kill $c; exit 1
