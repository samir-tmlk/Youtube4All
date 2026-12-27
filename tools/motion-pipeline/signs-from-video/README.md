# Signs from video

Copies signs from videos of real signers onto the avatar. No sign is animated or corrected by hand: every rule applies to
all signs, and a person only watches the result.

```
videos ──► SAM 3D Body (body) + WiLoR (hands) ──► one avatar clip per signer ──► broken ones rejected ──► one per sign
           on a graphics card                      contacts, front/back order     compared across signers
```

**This folder holds code only.** The videos, the movements copied from them, the lists of recordings and the votes stay in
`datasets/`, which Git ignores. Read [Licences](#licences) first: the packs made here from ASL Citizen may not be published.

## Steps

You need a graphics card (about 5 hours on an A100 for 1,492 recordings, estimated), Python 3.12 and Node.

```bash
# 1. On the graphics card machine (SSPCloud, Colab...), in a clone of this repository
TAKES=5 bash tools/motion-pipeline/signs-from-video/run_sam3d.sh   # up to five signers per sign; run again to resume

#    or open a notebook in Google Colab: colab_30_signs.ipynb reads the signs you list (30 examples are filled in),
#    colab_missing_signs.ipynb reads 35 signs that ASL Citizen lists under another name

# 2. On your computer, from the repository root
npm ci
uv venv --python 3.12 datasets/signs/env
uv pip install --python datasets/signs/env/bin/python -r tools/motion-pipeline/signs-from-video/requirements.txt
export PYTHON=$PWD/datasets/signs/env/bin/python SIGNS_DATA=$PWD/datasets/signs/work
mkdir -p $SIGNS_DATA/model $SIGNS_DATA/run                         # put the body model's mhr_model.pt in model/
cd tools/motion-pipeline/signs-from-video
$PYTHON intake.py $SIGNS_DATA/run/results FOLDER_WITH_THE_ZIPS     # checks and unpacks the results
$PYTHON rest.py && $PYTHON fk.py                                   # the avatar's rest pose, then every joint position

$PYTHON lexicon.py                                                 # what ASL-LEX knows about each sign: contact, place, words
#    $PYTHON lexicon.py all                                        # instead, for signs outside packs/asl-starter: see below

# 3. Build
./all.sh   ../../../datasets/signs/packs/first /tmp/signs          # measures everything, one signer per sign
./every.sh ../../../datasets/signs/packs/asl-every ../../../datasets/signs/packs/final /tmp/signs   # every signer, then the choice

# 4. Make the avatar say the word of each sign (generated, not copied from the signer: see ../README.md#mouthing)
(cd .. && uv run youtube4all-add-mouthing ../../datasets/signs/packs/final --out ../../datasets/signs/packs/final-mouthing \
   --words ../../datasets/signs/work/run/words.json)               # how to say names such as ALLOVERBODY
```

The result, `packs/final`, is a normal pack: signs without a usable video keep their clip from `packs/asl-starter`
(`BASE_PACK` names another one). `paths.py` lists every location.

## All 2,300 signs of ASL Citizen, or only the ones you need

The steps are the same. Two things change:

1. **Which signs are read** (step 1). ASL Citizen has 2,731 names for 2,301 signs, because some signs have several versions
   (`CAT1`, `CAT2`). Read all of them with `SIGNS=all`, or list the names you need in `colab_30_signs.ipynb`.
2. **`lexicon.py all`** instead of `lexicon.py` (end of step 2). It makes `datasets/signs/packs/base`: the starter pack plus an
   empty place for every other sign that was read. The next steps find it by themselves. To add signs later, read them, remove
   that folder, and run from `lexicon.py all` again.

```bash
SIGNS=all TAKES=5 bash tools/motion-pipeline/signs-from-video/run_sam3d.sh             # one machine
SIGNS=all TAKES=5 SHARD=0/4 bash tools/motion-pipeline/signs-from-video/run_sam3d.sh   # one of four; the others take 1/4, 2/4, 3/4
```

| | 1 signer per name | 5 signers per name | From |
|---|---|---|---|
| Recordings | 2,731 | 13,655 | |
| Graphics card (A100) | about 9 hours | about 46 hours | the 5 hours for 1,492 recordings above |
| Disk on your computer (`run/results`, `run/fk`) | about 3 GB | about 14 GB | 282 MB for 279 recordings |
| Steps 2 and 3 | about 1 hour | about 5 hours | on an Apple M2: 0.5 seconds per recording for `fk.py`, 3 minutes for 279 recordings in step 3 |

Take five signers if you can: with one, a bad recording cannot be replaced, and nothing shows that a signer used another sign.

**What was tested.** The build ran from the start on 279 recordings of 44 signs under their ASL Citizen names, 37 of which are not in
the starter pack. **All 2,300 signs were never built**: the figures above are calculated, and nobody has watched most of these
signs. Expect wrong ones: of 40 signs drawn at random from the first 242, 37 were good ([Results](#results)). `lexicon.py` finds
no words for MARIONETTE, MEACULPA, PROXIMALIZATION, UDDER and VLOG, which keep a still mouth.

## What each part does

| Part | Files |
|---|---|
| Read videos on the graphics card | `run_sam3d.sh`, `body.py`, `wilor_worker.py`, `colab_shutdown.py` |
| Turn poses into avatar clips | `intake.py`, `rest.py`, `fk.py`, `convert.py`, `hands.py`, `build.py` |
| Measure tracking and compare signers | `measure.py`, `choose.py`, `variant.py`, `pick.py` |
| Contact and order in depth | `contact.py` (hands that touch), `face.py`, `onbody.py` (head and chest), `front.py` (which arm is in front) |
| Clear collisions in the real player | `collide.sh`, `clear.py` |
| Every signer's version, and the choice | `every.py`, `rank.py`, `choose_final.py`, `slot.py`, `fill.py` |
| What is known about a sign before any video | `lexicon.py` (ASL-LEX: contact, place, number of hands, words) |
| Last repairs | `finish.sh`, `finish.py` |
| Checks | `placed.py`, `spaced.py`, `shake.py`, `ends.py`, `speeds.py`, `faithful.py` |
| Films and pages for voting | `shoot.sh`, `fetch.py`, `sample.py`, `pairs.py`, `pairs.sh`, `signers.py`, `fixed.py`, `review.py`, `look.py`, `sheet.py`, `sheets.py`, `cuts.py` |
| Tried and not used | `learned.py` |

One camera sees left, right, up and down well, but guesses depth. So depth is not trusted: hands that meet in the picture are
brought into contact, and the arm in front is the one that most signers of that sign put in front.

**Last repairs.** `finish.py` applies the same rules to every sign:

- A joint that jumps between two frames (tracking lost behind the other hand) is bridged smoothly.
- Where ASL-LEX says that the sign touches the head or the body, the hand goes to the skin, in depth only. It touches once, taps or
  stays, as ASL-LEX says.
- A hand that belongs on the chest is lowered if it landed on the avatar's neck, which is longer than it looks on a seated signer.
- The elbow turns out, by 25 degrees at most, when the forearm would enter the shirt.
- A repair is taken back when the collision check finds the hand inside something it was not in before.

`run/finish.json` lists what was done, and the contacts it could not make: look at those signs first.

On the 242 signs of the first build, it bridged jumps in 44 signs and put hands on the skin in 16. It took back 6 other repairs and
could not make 9 contacts. No sign collided more than before. 13 of the most changed signs were compared with their videos, not by a signer.

`choose_final.py` rejects a version when hands sink into the body, miss a contact, are placed wrongly, were tracked badly, or
move much less than the other signers'. It also cuts a long wait at the start, or a hand still on its way up from the lap, and speeds up versions much slower than the
other signers'. Among the versions left, it takes the signer the author tended to prefer in blind votes: `signers.asl-citizen.json`, one
number per anonymous signer code. It describes one person's taste, not how well anyone signs. `run/signers.json` replaces it,
and is needed for other videos. `run/approved.json` (`{"SIGN": "recording"}`) fixes the choice for single signs. The signer codes in `body.py` and `choose.py` (which signers to
read first, who is left-handed) are those of ASL Citizen: change them for other videos.

## Results

On 24 December 2026, 40 signs were drawn at random from the 142 that nobody had judged, and compared with their videos.

| Good | Small flaw, still clear | Wrong |
|---|---|---|
| 37 (92.5%, 95% interval 80–98%) | 2 | 1 |

What this does **not** show:

- One person judged, the author, who is not a signer. It measures whether the hands copy the video, not whether signers
  understand the avatar.
- These 40 signs had never been judged, but the choice between signers used the author's votes on other signs. What those votes
  say about signers is in `signers.asl-citizen.json`; the votes on single signs are not in this repository. Without them the
  code picks the same recording for 163 of the 242 new signs, and for 39 of these 40. The other 79 were not judged.
- The signer's face is not copied yet: only a generated mouthing of the word can be added. In ASL the face carries grammar and meaning.
- The rules for small movements and for long waits were added after this check, because of it. They have not been tested on
  new signs.
- 49 of the 291 signs had no usable video and keep their old clip.

No score was found that predicts which of two acceptable versions a person prefers. The ranking agreed with 20 of 35 votes,
then 10 of 18. A model trained on the first votes (`learned.py`) reached 74% in cross-validation on them, but 10 of 18 on new ones. The scores are
therefore used only to reject broken versions.

## Licences

The code is under the repository's MIT licence. What it uses is not:

| | Terms |
|---|---|
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) | Non-commercial research. Do not publish the videos or anything made from them. |
| [WiLoR](https://github.com/rolpotamias/WiLoR) | CC BY-NC-ND 4.0: non-commercial |
| [MANO](https://mano.is.tue.mpg.de/license.html) (inside WiLoR) | Non-commercial; may not be passed on |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE) | SAM License: publications must mention its use |
| [ASL-LEX 2.0](https://asl-lex.org) (downloaded by `lexicon.py`) | CC BY 4.0 |
| [MHR](https://github.com/facebookresearch/MHR/blob/main/LICENSE) (body model) | Apache 2.0 |

To publish a pack, use videos whose signers agreed to it, and get permission for the hand model.
