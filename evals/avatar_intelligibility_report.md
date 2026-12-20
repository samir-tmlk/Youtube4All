# Human-Trained → Rendered Avatar ASL Intelligibility Report

**Headline Avatar Modality:** All headline avatar scores below are evaluated on **actual rendered Three.js extension avatar `.mp4` videos** captured via `npm --prefix packages/extension run capture -- --view webcam` and processed through the **exact same MediaPipe pipeline** as human training videos (`max_width=320`, `frame_stride=2`, `output_face_blendshapes=False`, `±2`-frame active-hand trimming → 64 frames). Direct `.signclip.json` VRM FK scores are reported separately in Section 4 as a fast offline diagnostic proxy only.

**Integrity & Scope Guarantees:**
- **Zero avatar training data:** Both frozen recognizers — **Adult-2301** (`sign_recognizer_human_asl_citizen_2301.onnx`, `2,301` classes, random chance `0.043%`) and **GISLR-250** (`sign_recognizer_human_gislr.onnx`, `250` classes, random chance `0.40%`) — were trained from scratch **strictly on raw human videos/landmarks** (`retarget_pose_sequence_to_vrm()` bypassed completely).
- **No tuning on test results:** Neither model was retrained, re-selected, or tuned after any test or avatar evaluation.
- **Development-score disclosure (Retarget V2 on 171 words):** The paired `171`-word `test.csv` eval-only subset (`evals/test171_paired_error_audit.json`) was used for the paired human-vs-avatar retargeting error audit that motivated Retarget V2. Accordingly, **all Retarget V2 scores on the 171-word subset are explicitly labeled as *development scores***; the unseen-signer `packs/asl-starter` (`n = 58` / `n = 47`) subset was not used in the error audit.
- **Label merging:** Numbered ASL Citizen variants share one canonical label (`2,731` raw glosses → `2,301` classes).
- **Signer & take separation:** All `11` official `ASL_Citizen/splits/test.csv` signers and all `6,903` `train.csv[:3]` pack-candidate takes were excluded from Stage 2 training. Official signer `P1` (`104` clips in `train.csv`) is absent from Stage 2 training (`34` vs `35` `train.csv` signers) because **all `104/104` of `P1`'s clips fell within the first 3 takes per gloss (`train.csv[:3]`)** excluded as pack candidates. Across datasets (PopSign/GISLR vs. ASL Citizen), there is **no known signer overlap**.
- **Legacy v1 circular reports:** Earlier reports showing **88.40%** ([pack_recognition_asl_citizen_local.md](pack_recognition_asl_citizen_local.md)), **88.35%** ([pack_recognition_report.md](pack_recognition_report.md)), and **89.6% / 91.5%** cycle-consistency ([cycle_consistency_report.md](cycle_consistency_report.md)) used **`sign_recognizer_vrm.onnx`** (the legacy v1 **circular** 250-class GISLR model trained on VRM-retargeted direct FK joints, not raw humans).

---

## 1. Headline Rendered Avatar Intelligibility (`--view webcam` `.mp4` Videos)

| Benchmark | Model (`classes`) | Modality / Retargeter | `n` | Top-1 (95% Wilson CI) | Top-5 (95% Wilson CI) | Source File |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`adult_100` (`asl-citizen-local`, 0 take leakage)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4` (V1)** | 100 | **38.00%** (29.1–47.8%) | **59.00%** (49.2–68.1%) | [rendered_avatar_video_eval_adult100.json](rendered_avatar_video_eval_adult100.json) |
| └─ *Unseen-signer human val ceiling (exact 100 signs)* | Adult-2301 (2,301) | Real Human `.mp4` | 464 | 72.41% (68.2–76.3%) | 90.09% (87.0–92.5%) | `asl_citizen_trainval_human_cache` |
| **Paired 171 words (`test.csv` eval-only, 0 leakage)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4` (V1)** | 171 | **24.56%** (18.7–31.5%) | **60.23%** (52.8–67.3%) | [rendered_avatar_video_eval_adult2301_on_test171.json](rendered_avatar_video_eval_adult2301_on_test171.json) |
| **Paired 171 words *(development score — audit set)*** | Adult-2301 (2,301) | **Rendered Avatar `.mp4` (V2)** | 171 | **28.07%** (21.9–35.2%) *(+3.51 pp)* | **64.33%** (56.9–71.1%) *(+4.10 pp)* | [rendered_avatar_video_eval_adult2301_on_test171_v2.json](rendered_avatar_video_eval_adult2301_on_test171_v2.json) |
| └─ *Paired human takes (exact same 171 `test.csv` takes)* | Adult-2301 (2,301) | Real Human `.mp4` | 171 | 68.42% (61.1–74.9%) | 91.81% (86.7–95.1%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| └─ *All unseen `test.csv` human videos (11 signers, 171 words)* | Adult-2301 (2,301) | Real Human `.mp4` | 2,072 | 61.97% (59.9–64.0%) | 87.64% (86.2–89.0%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| **Paired 171 words (`test.csv` eval-only, cross-dataset)** | GISLR-250 (250) | **Rendered Avatar `.mp4` (V1)** | 171 | **23.98%** (18.2–30.9%) | **52.05%** (44.6–59.4%) | [rendered_avatar_video_eval_gislr_on_test171.json](rendered_avatar_video_eval_gislr_on_test171.json) |
| **Paired 171 words *(development score — audit set)*** | GISLR-250 (250) | **Rendered Avatar `.mp4` (V2)** | 171 | **19.30%** (14.1–25.9%) *(-4.68 pp)* | **47.95%** (40.6–55.4%) *(-4.10 pp)* | [rendered_avatar_video_eval_gislr_on_test171_v2.json](rendered_avatar_video_eval_gislr_on_test171_v2.json) |
| └─ *Paired human takes (exact same 171 `test.csv` takes)* | GISLR-250 (250) | Real Human `.mp4` | 171 | 57.89% (50.4–65.0%) | 81.29% (74.8–86.4%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| └─ *All unseen `test.csv` human videos (11 signers, 171 words)* | GISLR-250 (250) | Real Human `.mp4` | 2,072 | 50.77% (48.6–52.9%) | 77.03% (75.2–78.8%) | [stage2_test11_and_paired171_report.json](stage2_test11_and_paired171_report.json) |
| **Unseen-signer `packs/asl-starter` (43 val + 15 test)** | GISLR-250 (250) | **Rendered Avatar `.mp4` (V1)** | 58 | **24.14%** (15.0–36.5%) | **41.38%** (29.6–54.2%) | [rendered_avatar_video_eval_gislr_on_starter_unseen58.json](rendered_avatar_video_eval_gislr_on_starter_unseen58.json) |
| **Unseen-signer `packs/asl-starter` (43 val + 15 test)** | GISLR-250 (250) | **Rendered Avatar `.mp4` (V2)** | 58 | **24.14%** (15.0–36.5%) *(+0.00 pp)* | **50.00%** (37.5–62.5%) *(+8.62 pp)* | [rendered_avatar_video_eval_gislr_on_starter_unseen58_v2.json](rendered_avatar_video_eval_gislr_on_starter_unseen58_v2.json) |
| └─ *Paired raw PopSign human takes (exact 58 unseen takes)* | GISLR-250 (250) | Real Human Landmarks | 58 | 74.14% (61.6–83.7%) | 94.83% (85.9–98.2%) | [popsign_human_baseline_on_adult2301.json](popsign_human_baseline_on_adult2301.json) |
| **Unseen-signer `packs/asl-starter` (in Adult-2301 vocab)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4` (V1)** | 47 | **10.64%** (4.6–22.6%) | **27.66%** (16.9–41.8%) | [rendered_avatar_video_eval_adult2301_on_starter_unseen58.json](rendered_avatar_video_eval_adult2301_on_starter_unseen58.json) |
| **Unseen-signer `packs/asl-starter` (in Adult-2301 vocab)** | Adult-2301 (2,301) | **Rendered Avatar `.mp4` (V2)** | 47 | **14.89%** (7.4–27.7%) *(+4.25 pp)* | **31.91%** (20.4–46.2%) *(+4.25 pp)* | [rendered_avatar_video_eval_adult2301_on_starter_unseen58_v2.json](rendered_avatar_video_eval_adult2301_on_starter_unseen58_v2.json) |
| └─ *Paired raw PopSign human takes (exact 47 in-vocab takes)* | Adult-2301 (2,301) | Real Human Landmarks | 47 | 14.89% (7.4–27.7%) | 40.43% (27.6–54.7%) | [popsign_human_baseline_on_adult2301.json](popsign_human_baseline_on_adult2301.json) |

> **Note on GISLR-250 Top-1 on the 171-word ASL Citizen subset (`23.98% → 19.30%`):** GISLR-250 was trained on 99% one-handed PopSign smartphone recordings with lower elbow/wrist framing, while Adult-2301 was trained on two-handed adult webcam signing (`68.2%` two-handed). Retarget V2 lifts wrists to anatomically accurate adult webcam signing height (eliminating V1's `-0.19/-0.34` shoulder-width wrist drop), improving Adult-2301 on both benchmarks (`+3.51 pp` Top-1 / `+4.10 pp` Top-5 on the 171-word development set; `+4.25 pp` Top-1 / `+4.25 pp` Top-5 on unseen `asl-starter`, matching the `14.89%` raw human PopSign Top-1 ceiling) and lifting GISLR-250 Top-5 by `+8.62 pp` on unseen `asl-starter` (`41.38% → 50.00%`), while GISLR-250 dipped `-4.68 pp` Top-1 on two-handed ASL Citizen webcam clips.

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

**Root Cause — Smartphone One-Handed Recording Shift:** Only **1.0%** (`758 / 78,607`) of raw human PopSign recordings are two-handed (`51.0%` right-only, `37.7%` left-only, `10.3%` neither) because players held a smartphone in one hand, whereas `68.2%` of ASL Citizen webcam recordings are two-handed. Thus even raw human PopSign clips top out at ~14–16% Top-1 on the two-handed adult model — and our Retarget V2 rendered unseen-signer `asl-starter` avatar (`14.89% Top-1 / 31.91% Top-5`) now matches the `14.89%` raw human PopSign Top-1 ceiling (`~79%` of Top-5 ceiling).

---

## 4. Direct VRM 1.0 FK Offline Diagnostic Proxy (Secondary — Not Headline)

Evaluated directly on `.signclip.json` joints with `REST_POSE_BONES` matching `main`'s [pose.ts](file:///d:/Projets/Youtube4All/packages/extension/src/core/engine/pose.ts#L30-L38) (`upperArm (0, ±0.15, ±1.42)`, `lowerArm (0, ±0.3, 0)`, no hand rotation):

| Model & Pack (Direct `.signclip.json` FK) | Retargeter | `n` | Top-1 (95% CI) | Top-5 (95% CI) | Report |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Adult-2301 on `asl-citizen-local` (all in-vocab) | V1 | 2,300 | 22.74% (21.1–24.5%) | 43.39% (41.4–45.4%) | [pack_recognition_adult2301_on_citizen_local.md](pack_recognition_adult2301_on_citizen_local.md) |
| Adult-2301 on `test171` *(development score — audit set)* | V1 → **V2** | 171 | 25.73% → **46.78%** (39.5–54.2%) | 65.50% → **79.53%** (72.9–84.9%) | [pack_recognition_adult2301_on_test171_v2.md](pack_recognition_adult2301_on_test171_v2.md) |
| Adult-2301 on `packs/asl-starter` (all in-vocab) | V1 → **V2** | 242 | 7.44% → **8.26%** (5.4–12.4%) | 17.36% → **23.97%** (19.0–29.7%) | [pack_recognition_adult2301_on_starter.md](pack_recognition_adult2301_on_starter.md) |
| GISLR-250 on `packs/asl-starter` (in-distribution QC) | V1 → **V2** | 249 | 46.18% → **55.82%** (49.6–61.9%) | 73.09% → **83.53%** (78.4–87.6%) | [pack_recognition_gislr_on_starter_restpose.md](pack_recognition_gislr_on_starter_restpose.md) |

---

## 5. Retarget V2 Geometric Verification (`woman-a.glb` Contact, Continuity & Smoothness)

Direct measurement on the shipped realistic avatar (`woman-a.glb` via `AvatarBody` and `signCheck.test.ts`, **0/291 hands, 0/291 body, 0/291 legs** visible collisions):

### Face-Contact Surface-to-Surface Gaps (During Stroke)

Replacing the oversized initial V2 ellipsoid (`radii = 0.215, 0.220, 0.260` around `(0, 0.165, 0.025)`) with trajectory-level per-contact single-side clearance against the exact measured `woman-a.glb` head geometry (`center = (0, 0.160, 0.108)`, asymmetric extents `0.081` sideways, `0.107` up, `0.079` down, `0.061` forward, `0.114` back, `+ 0.008 m` finger radius) and horizontal-dominant palm compensation (preventing vertical mouth signs like `FOOD` and `TOOTH` from lifting onto the eyes):

| Sign | V1 (`d5574be`) | Initial V2 (`e7339ca`) | **Final V2** | Notes (`woman-a.glb` mouth `y=0.123`, eye `y=0.188`) |
| :--- | :---: | :---: | :---: | :--- |
| `LIPS` | 5.34 cm | 13.37 cm | **6.69 cm** | Right index at lip level |
| `TOOTH` | 2.97 cm | 10.09 cm | **3.38 cm** | Right index `y = 0.139–0.151 m` (teeth, well below eye) |
| `CHIN` | 3.74 cm | 9.79 cm | **1.21 cm** | Right index right on chin |
| `LISTEN` | 3.27 cm | 10.79 cm | **1.32 cm** | Left hand cleanly clearing ear |
| `MOUTH` | 5.61 cm | 10.40 cm | **3.66 cm** | 2.0 cm closer than V1 |
| `GLASSWINDOW` | 3.14 cm | 10.41 cm | **5.10 cm** | 5.3 cm closer than `e7339ca` |
| `APPLE` | 4.74 cm | 8.95 cm | **0.57 cm** | Left index touching cheek |
| `FOOD` | — | — | **0.63 cm** | Left index `y = 0.127–0.148 m` (center mouth, not eye; max step `0.7 cm/f`) |

### One-Frame Canonical Wrist Continuity (249 PopSign Starter Clips)

Selecting one consistent escape direction (`front`/`left`/`right`/`up`) per contiguous contact run and easing corrections in and out with a Lipschitz upper-envelope (`<= 1.8 cm/frame`) eliminates the per-frame side-flipping jumps from `3da009c`:

| Revision (249 Starter Clips) | Worst 1-Frame Jump (`dt <= 50ms`) | Clips `> 8 cm` | `GIRAFFE` Max Step | `FOOD` Max Step |
| :--- | :---: | :---: | :---: | :---: |
| V1 (`d5574be`) | 7.74 cm (`THAT`) | 0 | `< 3.5 cm` | `0.5 cm` |
| Per-frame V2 (`3da009c`) | 15.44 cm (`GIRAFFE`) | 2 | 15.44 cm | 9.91 cm |
| **Final V2 (Per-Contact Run)** | **6.72 cm (`HEAD`)** | **0** | **`< 3.5 cm`** | **`0.7 cm`** |

### World-Space Hand Rotation Smoothness (249 PopSign Clips vs. Raw Human Landmarks)

Tightening the world-space hand One-Euro filter (`min_cutoff = max(0.6, min_cutoff * 0.55)`, `beta * 0.5`, velocity clamp `14.0 rad/s` before deriving `q_hand_local`) eliminates the `2.3×` high-frequency wrist shake introduced in `e7339ca`:

| Source (249 Starter Takes) | 1st-Diff Velocity Median (p90) | 2nd-Diff Shake Median (p90) | Focus Signs 2nd-Diff (`ANY / GARBAGE / INTO / CHILD / HUNGRY`) |
| :--- | :---: | :---: | :---: |
| Raw Human PopSign Landmarks | 5.48°/f (20.01°) | 3.54°/f (15.16°) | `3.40 / 6.04 / 7.72 / 3.34 / 8.42°/f` |
| V1 (`d5574be`) | 1.46°/f (5.58°) | 0.39°/f (1.42°) | `0.74 / 0.45 / 1.99 / 0.43 / 1.98°/f` |
| Initial V2 (`e7339ca`) | 2.26°/f (8.52°) | 0.89°/f (3.50°) | `1.23 / 1.75 / 1.48 / 0.63 / 2.90°/f` |
| **Final V2** | **1.49°/f (5.31°)** | **0.43°/f (1.48°)** | **`0.84 / 0.88 / 0.73 / 0.31 / 1.81°/f`** |
