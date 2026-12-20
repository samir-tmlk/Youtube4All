# Human-Trained → Rendered Avatar ASL Intelligibility Report

**Headline Avatar Modality:** All headline avatar scores below are evaluated on **actual rendered Three.js extension avatar `.mp4` videos** captured via `npm --prefix packages/extension run capture -- --view webcam` and processed through the **exact same MediaPipe pipeline** as human training videos (`max_width=320`, `frame_stride=2`, `output_face_blendshapes=False`, `±2`-frame active-hand trimming → 64 frames). Direct `.signclip.json` VRM FK scores are reported separately in Section 5 as a fast offline diagnostic proxy only.

**Integrity & Scope Guarantees:**
- **Zero avatar training data:** Both frozen recognizers — **Adult-2301** (`sign_recognizer_human_asl_citizen_2301.onnx`, `2,301` classes, random chance `0.043%`) and **GISLR-250** (`sign_recognizer_human_gislr.onnx`, `250` classes, random chance `0.40%`) — were trained from scratch **strictly on raw human videos/landmarks** (`retarget_pose_sequence_to_vrm()` bypassed completely).
- **No tuning on test results:** Neither model was retrained, re-selected, or tuned after any test or avatar evaluation.
- **Label merging:** Numbered ASL Citizen variants share one canonical label (`2,731` raw glosses → `2,301` classes).
- **Signer & take separation:** All `11` official `ASL_Citizen/splits/test.csv` signers and all `6,903` `train.csv[:3]` pack-candidate takes were excluded from Stage 2 training. Official signer `P1` (`104` clips in `train.csv`) is absent from Stage 2 training (`34` vs `35` `train.csv` signers) because **all `104/104` of `P1`'s clips fell within the first 3 takes per gloss (`train.csv[:3]`)** excluded as pack candidates. Across datasets (PopSign/GISLR vs. ASL Citizen), there is **no known signer overlap**.
- **Legacy v1 circular reports:** Earlier reports showing **88.40%** ([pack_recognition_asl_citizen_local.md](pack_recognition_asl_citizen_local.md)), **88.35%** ([pack_recognition_report.md](pack_recognition_report.md)), and **89.6% / 91.5%** cycle-consistency ([cycle_consistency_report.md](cycle_consistency_report.md)) used **`sign_recognizer_vrm.onnx`** (the legacy v1 **circular** 250-class GISLR model trained on VRM-retargeted direct FK joints, not raw humans).

---

## 1. Headline Rendered Avatar Intelligibility (`--view webcam` `.mp4` Videos)

| Benchmark | Model (`classes`) | Modality | `n` | Top-1 (95% Wilson CI) | Top-5 (95% Wilson CI) | Source File |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`adult_100` (`asl-citizen-local`, 0 take leakage)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4`** | 100 | **38.00%** (29.1–47.8%) | **59.00%** (49.2–68.1%) | [rendered_avatar_video_eval_adult100.json](rendered_avatar_video_eval_adult100.json) |
| └─ *Unseen-signer human val ceiling (exact 100 signs)* | Adult-2301 (2,301) | Real Human `.mp4` | 464 | 72.41% (68.2–76.3%) | 90.09% (87.0–92.5%) | `asl_citizen_trainval_human_cache` |
| **Paired 171 words (`test.csv` eval-only, 0 leakage)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4`** | 171 | **24.56%** (18.7–31.5%) | **60.23%** (52.8–67.3%) | [rendered_avatar_video_eval_adult2301_on_test171.json](rendered_avatar_video_eval_adult2301_on_test171.json) |
| └─ *Paired human takes (exact same 171 `test.csv` takes)* | Adult-2301 (2,301) | Real Human `.mp4` | 171 | 68.42% (61.1–74.9%) | 91.81% (86.7–95.1%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| └─ *All unseen `test.csv` human videos (11 signers, 171 words)* | Adult-2301 (2,301) | Real Human `.mp4` | 2,072 | 61.97% (59.9–64.0%) | 87.64% (86.2–89.0%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| **Paired 171 words (`test.csv` eval-only, cross-dataset)** | GISLR-250 (250) | **Rendered Avatar `.mp4`** | 171 | **23.98%** (18.2–30.9%) | **52.05%** (44.6–59.4%) | [rendered_avatar_video_eval_gislr_on_test171.json](rendered_avatar_video_eval_gislr_on_test171.json) |
| └─ *Paired human takes (exact same 171 `test.csv` takes)* | GISLR-250 (250) | Real Human `.mp4` | 171 | 57.89% (50.4–65.0%) | 81.29% (74.8–86.4%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| └─ *All unseen `test.csv` human videos (11 signers, 171 words)* | GISLR-250 (250) | Real Human `.mp4` | 2,072 | 50.77% (48.6–52.9%) | 77.03% (75.2–78.8%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| **Unseen-signer `packs/asl-starter` (43 val + 15 test)** | GISLR-250 (250) | **Rendered Avatar `.mp4`** | 58 | **24.14%** (15.0–36.5%) | **41.38%** (29.6–54.2%) | [rendered_avatar_video_eval_gislr_on_starter_unseen58.json](rendered_avatar_video_eval_gislr_on_starter_unseen58.json) |
| └─ *Paired raw PopSign human takes (exact 58 unseen takes)* | GISLR-250 (250) | Real Human Landmarks | 58 | 74.14% (61.6–83.7%) | 94.83% (85.9–98.2%) | [popsign_human_baseline_on_adult2301.json](popsign_human_baseline_on_adult2301.json) |
| **Unseen-signer `packs/asl-starter` (in Adult-2301 vocab)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4`** | 47 | **10.64%** (4.6–22.6%) | **27.66%** (16.9–41.8%) | [rendered_avatar_video_eval_adult2301_on_starter_unseen58.json](rendered_avatar_video_eval_adult2301_on_starter_unseen58.json) |
| └─ *Paired raw PopSign human takes (exact 47 in-vocab takes)* | Adult-2301 (2,301) | Real Human Landmarks | 47 | 14.89% (7.4–27.7%) | 40.43% (27.6–54.7%) | [popsign_human_baseline_on_adult2301.json](popsign_human_baseline_on_adult2301.json) |

---

## 2. Full 11-Signer Official `test.csv` Human Test Re-Extraction (Stage 2 Frozen Model)

The original overnight report scored only **4 of 11** official `test.csv` signers (`ac_P15`, `ac_P17`, `ac_P18`, `ac_P22`, `n = 8,347`) from a legacy pre-fix cache extracted before MediaPipe's mixed-aspect-ratio reset bug was fixed. Re-extracting **all 11 official `test.csv` signers** (`32,756 / 32,941` videos, `99.44%` extracted, `185` skipped) with the fixed extractor and scoring the **exact same frozen model once** (100.0% ONNX vs. GPU parity, `max_abs_diff = 1.14e-5`):

| Evaluation Split | Extractor | Signers | `n` Clips | Top-1 (95% CI) | Top-5 (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Original 4 test signers (`ac_P15, P17, P18, P22`) | Legacy pre-fix | 4 | 8,347 | 59.51% (58.5–60.6%) | 83.41% (82.6–84.2%) |
| Same 4 test signers (`ac_P15, P17, P18, P22`) | **Fixed extractor** | 4 | 11,863 | **60.77%** (59.9–61.6%) | **84.25%** (83.6–84.9%) |
| Remaining 7 official test signers | **Fixed extractor** | 7 | 20,893 | **68.52%** (67.9–69.2%) | **90.43%** (90.0–90.8%) |
| **ALL 11 Official `test.csv` Signers (Headline Human Test)** | **Fixed extractor** | **11** | **32,756** | **65.71%** (65.2–66.2%) | **88.19%** (87.8–88.5%) |

**Why the score rose (+6.20 pp Top-1 overall):**
1. **Extractor fix (+1.26 pp on the same 4 signers):** Fixing MediaPipe `VIDEO` landmarker resets across mixed 16:9/4:3 resolutions recovered `3,516` dropped clips from those 4 signers and eliminated cross-resolution landmark drift.
2. **Full 11-signer coverage (+4.94 pp):** The original 4 signers (`60.77%`) were harder than the remaining 7 (`68.52%`); evaluating all 11 official `test.csv` signers removes 4-signer selection bias (per-signer range: `ac_P6` `49.06%` to `ac_P47` `84.05%` Top-1 / `98.25%` Top-5).

---

## 3. PopSign Raw Human Baseline on the Frozen Adult-2301 Model (`asl-starter` Ceiling)

To separate PopSign-vs-ASL-Citizen dataset domain shift from avatar rendering loss, we scored all `78,607` in-vocab raw human PopSign/GISLR recordings (`datasets/gislr_human_cache`) through the frozen Adult-2301 model (100.0% ONNX vs. GPU parity, `max_abs_diff = 7.15e-6`, [popsign_human_baseline_on_adult2301.json](popsign_human_baseline_on_adult2301.json)):

| Raw Human PopSign Subset | `n` Clips | Signs / Signers | Top-1 (95% CI) | Top-5 (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| All in-vocab PopSign raw human recordings | 78,607 | 208 / 21 | **14.35%** (14.1–14.6%) | **30.12%** (29.8–30.4%) |
| Exact `171` non-numbered overlap words | 64,638 | 171 / 21 | **14.18%** (13.9–14.4%) | **30.20%** (29.8–30.6%) |
| Exact `starter_60` words | 22,501 | 60 / 21 | **14.04%** (13.6–14.5%) | **29.91%** (29.3–30.5%) |
| Exact `207` takes retargeted into `packs/asl-starter` | 207 | 207 / 21 | **15.94%** (11.6–21.5%) | **34.30%** (28.2–41.0%) |
| Exact `47` unseen-signer starter takes in Adult-2301 vocab | 47 | 47 / 4 | **14.89%** (7.4–27.7%) | **40.43%** (27.6–54.7%) |

**Root Cause — Smartphone One-Handed Recording Shift:** Only **1.0%** (`758 / 78,607`) of raw human PopSign recordings are two-handed (`51.0%` right-only, `37.7%` left-only, `10.3%` neither) because players held a smartphone in one hand, whereas `68.2%` of ASL Citizen webcam recordings are two-handed. Thus even raw human PopSign clips top out at ~14–16% Top-1 on the two-handed adult model — and our rendered unseen-signer `asl-starter` avatar (`10.64% Top-1 / 27.66% Top-5`) retains **~71%** of that raw human PopSign ceiling.

---

## 4. Direct VRM 1.0 FK Offline Diagnostic Proxy (Secondary — Not Headline)

Evaluated directly on `.signclip.json` joints with `REST_POSE_BONES` matching `main`'s [pose.ts](file:///d:/Projets/Youtube4All/packages/extension/src/core/engine/pose.ts#L30-L38) (`upperArm (0, ±0.15, ±1.42)`, `lowerArm (0, ±0.3, 0)`, no hand rotation):

| Model & Pack (Direct `.signclip.json` FK) | `n` | Top-1 (95% CI) | Top-5 (95% CI) | Report |
| :--- | :---: | :---: | :---: | :--- |
| Adult-2301 on `asl-citizen-local` (all in-vocab) | 2,300 | 22.74% (21.1–24.5%) | 43.39% (41.4–45.4%) | [pack_recognition_adult2301_on_citizen_local.md](pack_recognition_adult2301_on_citizen_local.md) |
| Adult-2301 on `packs/asl-starter` (all in-vocab) | 242 | 7.44% (4.8–11.5%) | 17.36% (13.1–22.6%) | [pack_recognition_adult2301_on_starter.md](pack_recognition_adult2301_on_starter.md) |
| GISLR-250 on `packs/asl-starter` (in-distribution QC) | 249 | 46.18% (40.1–52.4%) | 73.09% (67.3–78.2%) | [pack_recognition_gislr_on_starter_restpose.md](pack_recognition_gislr_on_starter_restpose.md) |
