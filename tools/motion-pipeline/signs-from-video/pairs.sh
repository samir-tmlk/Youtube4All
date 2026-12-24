#!/bin/bash
# ROUND=2 pairs.sh PACK WORK [plan|plan2] : choose the pairs, fetch the real signers, film both avatars three at a time, make the page
. "$(dirname "$0")/env.sh"; P=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd); cd "$HERE"; set -e
$PY pairs.py $P ${3:-plan}; PICKS=pairs-real.json $PY fetch.py
for k in a b; do for i in 0 1 2; do
  $PY -c "import json;print(','.join([p['$k'] for p in json.load(open('$RUN/pairs-round${ROUND:-1}.json'))][$i::3]))" > $O/$k$i.keys; tr , '\n' < $O/$k$i.keys | sed 's/__.*//' > $O/$k$i.signs
  $PY slot.py $P $O/pack-$k$i $(cat $O/$k$i.keys); done
  for i in 0 1 2; do ./shoot.sh $O/pack-$k$i $O/$k$i $O/$k$i.signs & done; wait; done
$PY pairs.py $P page $O
