# Matched test of the motion capture, 27 December 2026

**Question:** does copying signs with SAM 3D Body and WiLoR (`tools/motion-pipeline/signs-from-video`) keep more of a sign than
the MediaPipe pipeline used before?

**Answer:** yes, by this measure. On the same 65 recordings, the right sign is among the recognizer's five first guesses for 92%
of the avatar's signs instead of 74%. For its very first guess the gain (48% to 62%) could still be chance.

## Setup

- **Same recordings.** Both pipelines copied the same 65 ASL Citizen videos, one per sign.
- **Same everything else.** Same avatar (`woman-b`), camera, video format and recognizer. Only the motion differs.
- **Recognizer:** Adult-2301, trained only on videos of people, 2,301 possible answers. None of the 65 recordings was in its
  training set (see [Which recordings](#which-recordings)).
- **Human reference:** the recognizer's score on the original 65 videos.

## Results

95% Wilson intervals in brackets. The test compares the two pipelines sign by sign (exact McNemar).

| 65 signs | Top-1 | Top-5 |
| :--- | :---: | :---: |
| MediaPipe pipeline | 47.7% (36–60) | 73.8% (62–83) |
| SAM 3D Body + WiLoR | **61.5%** (49–72) | **92.3%** (83–97) |
| Original human videos | 72.3% (60–82) | 96.9% (89–99) |
| Signs gained / lost | 14 / 5 | 13 / 1 |
| p | 0.064 | **0.002** |

A second run on the same videos gave the same top-5 for both pipelines (73.8% and 92.3%). The other scores moved by at most one
sign, because hand tracking varies a little between runs: top-1 46.2% and 61.5% (p = 0.041), human videos 70.8% and 95.4%. The top-1 gain is
therefore treated as unproven.

### With the rules of 28 December

Rules were added after this test: fingers that keep their shape, hands that point as in the video, hands that reach each other, and arms that stay out
of the body. The 65 signs were built again from the same recordings, with the same faces, and filmed the same way. The earlier videos
were scored again in the same session.

| 65 signs | Top-1 | Top-5 |
| :--- | :---: | :---: |
| SAM 3D Body + WiLoR, as above | 60.0% (48–71) | 92.3% (83–97) |
| With the new rules | 63.1% (51–74) | 90.8% (81–96) |
| Signs gained / lost | 5 / 3 | 1 / 2 |
| p | 0.73 | 1.0 |

**The recognizer sees no difference.** The rules correct flaws that a person sees, such as a finger that trembles or an arm inside the
body. On the second recognizer (55 signs) top-1 goes from 34.5% to 38.2% and top-5 from 76.4% to 70.9%; neither is significant
(p = 0.69 and 0.25). The headline figures stay those of the first test.

### Which recordings

The recognizer's training left out the 11 official test signers and the first three training recordings of each sign. The 65 recordings belong
to one of these two groups; this was checked file by file. An earlier selection of 72 counted numbered variants (CLOUD1, CLOUD2) as separate signs
and so let in 7 recordings that had been used for training. They were removed. With them, top-5 was 75.0% and 93.1%.

### Signers the recognizer had never seen

The recordings were new to the recognizer, but not all the people in them: it had been trained on other videos of two of the four
signers. Split by signer:

| | n | Pipeline | Top-1 | Top-5 |
| :--- | :---: | :--- | :---: | :---: |
| Signers seen in training (P37, P40) | 43 | MediaPipe | 51.2% | 74.4% |
| | | SAM 3D Body + WiLoR | 58.1% | 90.7% |
| | | Human | 79.1% | 100% |
| Signers never seen (P48, P49) | 22 | MediaPipe | 40.9% | 72.7% |
| | | SAM 3D Body + WiLoR | 68.2% | 95.5% |
| | | Human | 59.1% | 90.9% |

The gain goes the same way in both groups. With 22 signs, the second group is too small to be conclusive alone (p = 0.070 and 0.063).

### A second recognizer

GISLR-250 was trained on another collection (PopSign, filmed with phones) and never saw ASL Citizen. It knows 55 of the 65 signs.

| 55 signs | Top-1 | Top-5 |
| :--- | :---: | :---: |
| MediaPipe pipeline | 25.5% | 65.5% |
| SAM 3D Body + WiLoR | 34.5% | 76.4% |
| Original human videos | 47.3% | 74.5% |

It moves the same way, but the differences are not significant.

## Limits

- **A recognizer is not a signer.** No fluent signer has formally evaluated the avatar. This does not measure intelligibility.
- **The recordings favour the new pipeline.** They are the ones it had kept after rejecting its own broken results, partly using the author's blind
  votes. The MediaPipe pipeline had to use the same ones. The recognizers took no part in that choice.
- **Faces differ.** The clips of the new pipeline also carried facial expressions, the others did not. The expressions come from
  code that is not in this repository yet.
- **Small sample:** 65 signs, one take each, four signers.
- **Do not compare with the 171-sign results** in [avatar_intelligibility_report.md](avatar_intelligibility_report.md): the signs are different.

## The signs in this repository

These results are **not** those of `packs/asl-starter`, the pack in this repository. Of its 291 signs, 249 were made from
phone videos (PopSign) with the MediaPipe pipeline and 42 were written in code. On the same 65 signs, with the same
avatar and recognizer, it reaches 5 of 65 (7.7%) top-1 and 16 of 65 (24.6%) top-5. That is not a comparison of pipelines, because the recordings differ too.
It was measured before 40 of the 42 signs written in code were redone (`packages/extension/scripts/coded-signs`) and before
generated mouthing was added to all of them (`youtube4all-add-mouthing`).

The new signs are copied from ASL Citizen, whose terms do not allow sharing them. To build them yourself, see
[`tools/motion-pipeline/signs-from-video`](../tools/motion-pipeline/signs-from-video/README.md). The per-sign results and
rendered videos stay local for the same reason.
