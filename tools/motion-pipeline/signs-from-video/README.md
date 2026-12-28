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

To copy the signer's eyebrows, closed eyes and smiles as well, do [Faces](#faces) between steps 3 and 4.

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

**What was tested.** The 30 signs of `colab_30_signs.ipynb` went through every step, from Google Colab to the avatar: all 155 recordings
could be used, all 30 signs were built, and steps 2 and 3 took 3 min 35 s on an Apple M2. The author, who is not a signer, compared
them with the videos: 28 were good, the fingers of STAND_UP did not reach the palm, and the index of DOCTOR moved while the signer
held it still. The rules for fingers and for hands on hands below come from these two signs, and apply to every sign. A first
version of them took DOCTOR from a signer who sits turned to the side, and the avatar's arm went through its body; the rule for arms
comes from there. The 30 signs were built again with all the rules; that build has not been scored again.

**All 2,300 signs were never built**: the figures above are calculated, and nobody has watched most of these
signs. Expect wrong ones: of 40 signs drawn at random from the first 242, 37 were good ([Results](#results)). `lexicon.py` finds
no words for MARIONETTE, MEACULPA, PROXIMALIZATION, UDDER and VLOG, which keep a still mouth.

## Faces

In ASL the face carries grammar: eyebrows go down for WHO and WHERE, and up for a yes/no question. This step copies the signer's
**eyebrows**, **eyes that stay shut** (SLEEP) and **smiles or frowns**. It does not copy the other mouth movements: step 4 makes them from the word.

**One file has to come from you.** The face is measured on [FLAME](https://flame.is.tue.mpg.de), a head model that may not be passed on, so it is not
in this repository and the scripts cannot download it:

1. Make a free account on <https://flame.is.tue.mpg.de> and accept the licence (non-commercial use only).
2. Download **FLAME 2020**. FLAME 2023 does not work here: its expressions are numbered differently.
3. Put `FLAME2020.zip` in `datasets/signs/work/model/`, without opening it.

Then, with `PYTHON` and `SIGNS_DATA` set as in step 2. No graphics card is needed, but Google Chrome and ffmpeg are:

```bash
uv pip install --python $PYTHON -r requirements.txt -r faces/requirements.txt
./faces.sh ../../../datasets/signs/packs/asl-every ../../../datasets/signs/packs/final ../../../datasets/signs/packs/final-faces /tmp/signs
(cd .. && uv run youtube4all-add-mouthing ../../datasets/signs/packs/final-faces --out ../../datasets/signs/packs/final-mouthing \
   --words ../../datasets/signs/work/run/words.json --feelings FUNNY,PROUD)     # signs that should keep the signer's smile or frown
```

`faces.sh` downloads the other models (about 590 MB, each checked against a known fingerprint), films the avatar's eyebrows once, downloads the videos it needs from ASL
Citizen, and reads them. It can be stopped and started again. `AVATAR=man-a ./faces.sh ...` makes the faces for another avatar. For your own videos, put them
in `run/videos/` under the names of their recordings.

| Step | File |
|---|---|
| Find and check the models | `faces/models.py` |
| Film the avatar moving its eyebrows, and read that film | `faces/calibrate.py` |
| Read the signers: eyebrows (SMIRK), depth of the mouth (SHeaP), lips (FAN), closed eyes (MediaPipe) | `faces/read.py` |
| What the numbers mean on FLAME's head, and which point of the avatar belongs to which point of FLAME | `faces/head.py`, `faces/avatar.py` |
| The avatar's lips with the measures of the signer's | `faces/lips.py` |
| Add it all to the clips; `run/faces/report.json` lists the strongest shapes of each sign | `faces/tracks.py` |

How it works:

- **Against the signer's own face.** Some people always sign with raised eyebrows. Each signer is compared with how they look before signing, and with their
  usual eyebrows over several signs. With fewer than five recordings of a signer, only the first is known.
- **The avatar is read by the same model.** SMIRK sees eyebrows move less than they do. It makes the same error on the avatar, so the error cancels out.
- **Hidden faces.** While a hand covers the mouth or the eyes, or the picture is blurred, the face stays as it was just before and after.

**What was tested.** On 28 December 2026 the step was run in a new Python environment, with the models downloaded again and only `FLAME2020.zip` supplied. The 30 signs of
`colab_30_signs.ipynb` all got a face, in 1 min 51 s without the downloads (50 recordings, Apple M2). The 242 signs of the first build took 13 minutes on the same
computer, with 2.7 GB of memory at most. The author had approved faces for those signs, made with an earlier version of this code. Compared with them:

| | Agreement over time | Agreement of the strongest moment |
|---|---|---|
| Eyebrows (three shapes), 242 signs | 0.999 or more | 0.997 or more |
| Smiles, 242 signs | 0.85 | 0.87 |
| Frowns, 242 signs | 0.79 | 0.85 |

These are correlations with the earlier version, not with the signers: they show that the result can be repeated, not that it is right. The mouth differs because the earlier
version also used many more recordings of some signs.

**Limits.** A grimace can be read as a smile (WORRY). Raised eyebrows are the same on both sides. No fluent signer has checked the faces, and packs made with them from ASL Citizen may not be published.

## What each part does

| Part | Files |
|---|---|
| Read videos on the graphics card | `run_sam3d.sh`, `body.py`, `wilor_worker.py`, `colab_shutdown.py` |
| Turn poses into avatar clips | `intake.py`, `rest.py`, `fk.py`, `convert.py`, `hands.py`, `still.py` (fingers that keep their shape), `build.py` |
| Measure tracking and compare signers | `measure.py`, `choose.py`, `variant.py`, `pick.py` |
| Contact and order in depth | `contact.py` (hands that touch), `face.py`, `onbody.py` (head and chest), `front.py` (which arm is in front) |
| Clear collisions in the real player | `collide.sh`, `clear.py` |
| Every signer's version, and the choice | `every.py`, `rank.py`, `choose_final.py`, `slot.py`, `fill.py` |
| What is known about a sign before any video | `lexicon.py` (ASL-LEX: contact, place, number of hands, handshape, words) |
| Last repairs | `finish.sh`, `finish.py` |
| The signer's face | `faces.sh`, `faces/` ([Faces](#faces)) |
| Checks | `placed.py`, `spaced.py`, `shake.py`, `ends.py`, `speeds.py`, `faithful.py` |
| Films and pages for voting | `shoot.sh`, `fetch.py`, `sample.py`, `pairs.py`, `pairs.sh`, `signers.py`, `fixed.py`, `review.py`, `look.py`, `sheet.py`, `sheets.py`, `cuts.py` |
| Tried and not used | `learned.py` |

One camera sees left, right, up and down well, but guesses depth. So depth is not trusted: hands that meet in the picture are
brought into contact, and the arm in front is the one that most signers of that sign put in front.

**Hands out of the picture.** SAM 3D Body also guesses the arms that the video does not show. A hand that is never seen does not sign, so a
one-handed sign keeps its other arm down.

**Fingers.** A finger that points at the camera is often misread: it seems to bend and stretch while the signer holds it still. Where
ASL-LEX says that the handshape does not change during the sign, `still.py` keeps one shape, averaged from the signer's own fingers.
A straight finger is read when its two outer joints are straight, and its knuckle may still bend slowly. The signer's own fingers are
kept as they are when the handshape changes, when it is a curved or loose one, or when the signer uses another one than ASL-LEX.
`hands.py` also turns each hand so that it points where it does in the video.

**Last repairs.** `finish.py` applies the same rules to every sign:

- A joint that jumps between two frames (tracking lost behind the other hand) is bridged smoothly.
- Where ASL-LEX says that the sign touches the head or the body, the hand goes to the skin, in depth only. It touches once, taps or
  stays, as ASL-LEX says.
- Where ASL-LEX says that the hand touches the other hand, which waits, and it stops less than 3 cm away, it goes all the way.
- A hand that belongs on the chest is lowered if it landed on the avatar's neck, which is longer than it looks on a seated signer.
- The elbow turns out, by 25 degrees at most, when the forearm would enter the shirt. When that is not enough, both hands come forward
  together, by 5 cm at most, unless the sign touches the head or the body.
- A repair is taken back when the collision check finds the hand inside something it was not in before.

`run/finish.json` lists what was done, and the contacts it could not make: look at those signs first.

On the 242 signs of the first build, it bridged jumps in 44 signs and put hands on the skin in 16. It took back 6 other repairs and
could not make 9 contacts. No sign collided more than before. 13 of the most changed signs were compared with their videos, not by a signer.

The rules for fingers and hand directions came later. On the same 242 signs they moved the fingers of 69 signs by more than 5 degrees.
Visible overlaps of hands went from 12 to 11. 19 of the changed signs were compared with their videos, again not by a signer.

The collision check only looks at hands, so forearms are measured apart. On the same 242 signs, 22 forearms went more than 5 mm into the
shirt; after the rule for arms, 3 do: WATER (20 mm), MANY (13 mm) and BROWN (6 mm). 12 of these signs were compared with their videos.

`choose_final.py` rejects a version when hands or forearms sink into the body, miss a contact, are placed wrongly, were tracked badly, or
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
- These 40 signs had no face. [Faces](#faces) can be copied now, but no fluent signer has checked whether they carry the right grammar and meaning.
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
| [FLAME 2020](https://flame.is.tue.mpg.de/modellicense.html) (faces) | Non-commercial; may not be passed on |
| [SHeaP](https://github.com/nlml/sheap) (faces) | CC BY-NC 4.0: non-commercial |
| [SMIRK](https://github.com/georgeretsi/smirk) (faces) | MIT |
| [FAN](https://github.com/1adrianb/face-alignment) (faces) | BSD |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) (faces) | Apache 2.0 |
| [MHR](https://github.com/facebookresearch/MHR/blob/main/LICENSE) (body model) | Apache 2.0 |

To publish a pack, use videos whose signers agreed to it, and get permission for the hand model.
