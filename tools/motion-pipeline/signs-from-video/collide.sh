#!/bin/bash
# collide.sh PACK WORK [SIGN,SIGN...] : engine collision check in three parts at once; writes WORK/measure.json
. "$(dirname "$0")/env.sh"; P=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd); rm -f "$O"/m?.json
"$PY" - "$P" "$O" "$3" <<'PY'
import json, os, sys
p, o, only = sys.argv[1:4]; m = json.load(open(p + "/manifest.json")); import paths; picks = paths.read("picks.json")
signs = [s for s in m["signs"] if (s["sign_id"] in only.split(",") if only else s["sign_id"] in picks or "__" in s["sign_id"])]  # SIGN__VERSION__SIGNER: from every.py
for i in range(3):
    d = f"{o}/p{i}"; os.makedirs(d, exist_ok=True)
    if not os.path.islink(d + "/clips"): os.symlink(p + "/clips", d + "/clips")
    json.dump({**m, "signs": signs[i::3]}, open(d + "/manifest.json", "w"))
PY
cd "$REPO/packages/extension"
for i in 0 1 2; do node scripts/pack-engine.mjs measure --pack "$O/p$i" --out "$O/m$i.json" > "$O/m$i.log" 2>&1 & done; wait
"$PY" -c "
import json,sys
d={}
for i in range(3): d.update(json.load(open('$O/m%d.json'%i)))
json.dump(d,open('$O/measure.json','w'));print(len(d),'signs checked')"
