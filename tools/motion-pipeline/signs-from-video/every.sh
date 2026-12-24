#!/bin/bash
# every.sh EVERY_PACK FINAL_PACK WORK : build every signer's version, reject the broken ones, keep one per sign (after all.sh)
set -e; . "$(dirname "$0")/env.sh"; mkdir -p "$1" "$2" "$3"; P=$(cd "$1" && pwd); F=$(cd "$2" && pwd); O=$(cd "$3" && pwd); cd "$HERE"
$PY every.py "$P"; ./collide.sh "$P" "$O"; cp "$O/measure.json" "$P/engine.json"
$PY rank.py "$P"; $PY choose_final.py "$P"
$PY slot.py "$P" "$F" "$($PY -c "
import json;f=json.load(open('$RUN/final.json'))
print(','.join(f\"{v['key']}@{v['ms']}@{v['from']}\" if v['ms'] != v['natural'] or v['from'] else v['key'] for v in f.values()))")"
$PY fill.py "$F"
