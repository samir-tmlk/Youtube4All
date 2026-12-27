"""Complete a pack with today's clips for the signs that have no new version: python fill.py PACK
A new sign without a usable recording has no clip at all: it is left out, and named."""

import json
import os
import shutil
import sys

import lexicon
import paths

out = os.path.abspath(sys.argv[1]) + "/"
m = json.load(open(paths.BASE + "manifest.json"))
new = {s["sign_id"]: s for s in json.load(open(out + "manifest.json"))["signs"]}
signs, lost = [], []
for s in m["signs"]:
    if s["sign_id"] in new:
        s = {**s, "clip_path": new[s["sign_id"]]["clip_path"]}
    elif not json.load(open(paths.BASE + s["clip_path"]))["bone_tracks"]:
        lost.append(s["sign_id"])
        continue
    else:
        shutil.copy(paths.BASE + s["clip_path"], out + s["clip_path"])
    clip = json.load(open(out + s["clip_path"]))
    signs.append({**s, "duration_ms": clip["duration_ms"]})
m = {**m, "signs": signs}
if m["pack_id"] == lexicon.NEW_PACK:  # Synonyms once it is known which signs are there
    from motion_pipeline.synonym_enrichment import enrich_manifest_aliases
    from sign_dsl import PackManifest

    m = enrich_manifest_aliases(PackManifest(**m)).model_dump(mode="json", exclude_none=True)
json.dump(m, open(out + "manifest.json", "w"))
print(len(signs), "signs in the pack; left out, no usable recording:", lost)
