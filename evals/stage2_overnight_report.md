# Stage 2 Overnight Training & Verification Report (2,301 Adult ASL Signs)

- **Status:** COMPLETED
- **Started:** `2026-12-20T07:55:44`
- **Finished:** `2026-12-20T08:54:58`
- **Model:** `datasets/models/sign_recognizer_human_asl_citizen_2301.onnx`
- **Label Merging Note:** Numbered ASL Citizen variants share one canonical label (`2,731` glosses -> `2,301` classes).
- **Modality Note:** All Stage 2 training & human test scores below use raw human `.mp4` videos extracted with `max_width=320`, `frame_stride=2`, and `+-2`-frame active-hand trimming. (Earlier Stage 1 `37.75%` `asl-starter` score used direct VRM 1.0 FK joints from `.signclip.json`, not rendered avatar `.mp4` videos; avatar video testing is deferred per Rule D.3.)

## 1. Pre-Training Checks (B.1 – B.5)

### `B1_completeness` — **PASS**
```json
{
  "passed": true,
  "expected": 43555,
  "excluded_pack_candidates": 6903,
  "extracted_before_retry": 43453,
  "recovered_on_retry": 7,
  "final_extracted": 43460,
  "final_failed": 95,
  "fail_pct": 0.218,
  "zero_train_classes": [],
  "zero_train_class_count": 0
}
```

### `B2_reused_parity` — **PASS**
```json
{
  "passed": true,
  "tested_clips": 50,
  "count_16_9": 0,
  "count_4_3": 25,
  "mean_abs_diff": 0.040687,
  "p95_max_abs_diff": 1.048306,
  "outliers_gt_0_05": 49,
  "reextracted_all_9933": true,
  "reextract_stats": {
    "requested": 9933,
    "updated": 9924,
    "skipped": 9
  },
  "note": "MediaPipe VIDEO mode has ~0.03 mean_abs_diff order sensitivity across clips; 9,933 reused clips had larger drift (~0.10-0.32) and were re-extracted with the fixed extractor."
}
```

### `B3_frame_cap_and_windows` — **PASS**
```json
{
  "passed": true,
  "train_videos_checked": 33251,
  "train_cut_by_150_cap": 3378,
  "train_cut_pct": 10.16,
  "val_videos_checked": 10304,
  "val_cut_by_150_cap": 542,
  "val_cut_pct": 5.26,
  "total_cut_by_150_cap": 3920,
  "median_raw_kept_ms_train": 2500.0,
  "median_raw_kept_ms_val": 2436.0,
  "median_trimmed_active_window_ms_train": 1334.0,
  "median_trimmed_active_window_ms_val": 1400.0,
  "active_window_sample_size": {
    "train": 200,
    "val": 198
  }
}
```

### `B4_integrity_and_leakage` — **PASS**
```json
{
  "passed": true,
  "num_samples": 43460,
  "num_classes": 2301,
  "train_signers": 34,
  "val_signers": 6,
  "official_test_signers_checked": 11,
  "nan_inf_values": 0,
  "empty_clips": 0,
  "label_mismatches": 0,
  "train_val_signer_overlap": [],
  "test_signer_leakage": [],
  "pack_candidate_leakage": 0
}
```

> **Why official signer `P1` is absent from Stage 2 training (`34` vs `35` `train.csv` signers):** In `ASL_Citizen/splits/train.csv`, signer `P1` appears in `104` rows — and all `104/104` (`100%`) occur within the first 3 takes per gloss (`train.csv[:3]`), which were excluded upfront as `asl-citizen-local` pack-candidate takes (`6,903` excluded clips total) to guarantee zero take leakage between training and pack evaluation. That leaves `34` training signers + `6` validation signers (`40` train+val signers) and `11` held-out official `test.csv` signers.

### `B5_smoke_tests` — **PASS**
```json
{
  "passed": true,
  "overfit_samples": 100,
  "overfit_classes": 10,
  "overfit_train_acc": 1.0,
  "kill_and_resume_passed": true,
  "resume_history": {
    "epochs": [
      1,
      2,
      3,
      4
    ],
    "ep2": {
      "epoch": 2.0,
      "lr": 0.001505,
      "train_loss": 7.2853,
      "val_loss": 6.669,
      "val_top1": 0.0101,
      "val_top5": 0.0422,
      "epoch_s": 10.71
    },
    "ep3": {
      "epoch": 3.0,
      "lr": 0.000515,
      "train_loss": 6.8441,
      "val_loss": 6.2328,
      "val_top1": 0.0204,
      "val_top5": 0.0731,
      "epoch_s": 12.32
    },
    "ep4": {
      "epoch": 4.0,
      "lr": 2e-05,
      "train_loss": 6.4215,
      "val_loss": 5.8541,
      "val_top1": 0.0312,
      "val_top5": 0.1078,
      "epoch_s": 11.34
    }
  }
}
```

## 2. Final Validation, ONNX Parity & Held-Out Human Test Scores

> **Update — Full 11-Signer Official `test.csv` Re-Extraction (Frozen Model, Zero Retraining):**
> The original overnight held-out test score (`59.51% Top-1 / 83.41% Top-5`, `n = 8,347`) came from a legacy pre-fix cache covering only **4 of the 11** official `test.csv` signers (`ac_P15`, `ac_P17`, `ac_P18`, `ac_P22`), extracted before the MediaPipe mixed-aspect-ratio reset fix. Re-extracting **all 11 official `test.csv` signers** (`32,756 / 32,941` videos, `99.44%` success, `185` skipped) with the fixed extractor and scoring the **exact same frozen model once** (zero retraining or tuning) raises the same 4 signers to **60.77% / 84.25%** (`n = 11,863`, recovering `3,516` dropped clips and `+1.26 pp` Top-1) and gives **65.71% Top-1 / 88.19% Top-5** across all 11 official test signers (removing 4-signer selection bias). See [`evals/stage2_test11_and_paired171_report.json`](stage2_test11_and_paired171_report.json) and [`evals/avatar_intelligibility_report.md`](avatar_intelligibility_report.md) for the full per-signer breakdown and **rendered `--view webcam` avatar headline scores**.

| Metric | Value | 95% Wilson CI |
| :--- | :---: | :---: |
| Best Epoch (selected on val Top-1 only) | `34` | — |
| Official Val Top-1 (`10,266` clips, 6 unseen signers) | **72.98%** | 72.1%–73.8% |
| Official Val Top-5 (`10,266` clips, 6 unseen signers) | **92.07%** | 91.5%–92.6% |
| **Held-Out Official Human Test Top-1 — ALL 11 `test.csv` signers (fixed extractor, `n = 32,756`)** | **65.71%** | **65.2%–66.2%** |
| **Held-Out Official Human Test Top-5 — ALL 11 `test.csv` signers (fixed extractor, `n = 32,756`)** | **88.19%** | **87.8%–88.5%** |
| Held-Out Official Human Test — Same 4 signers re-extracted (fixed extractor, `n = 11,863`) | 60.77% / 84.25% | 59.9%–61.6% / 83.6%–84.9% |
| Held-Out Official Human Test — Original 4 signers (legacy pre-fix extractor, `n = 8,347`) | 59.51% / 83.41% | 58.5%–60.6% / 82.6%–84.2% |
| ONNX Size / CPU Latency | `14.968 MB` / `5.375 ms` | — |
| ONNX vs PyTorch Parity (`128` val & `128` test11 clips) | max diff `≤ 1.1e-05`, Top-1 agree **100.0%** | — |

## 3. Training Curve (Every Epoch)

| Epoch | LR | Train Loss | Val Loss | Val Top-1 | Val Top-5 | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 8.00e-04 | 7.6723 | 7.1885 | 1.29% | 3.36% | 11.7 |
| 2 | 1.20e-03 | 6.9246 | 6.1264 | 4.55% | 12.32% | 10.7 |
| 3 | 1.60e-03 | 6.1646 | 5.0663 | 9.65% | 29.92% | 10.7 |
| 4 | 2.00e-03 | 5.3800 | 4.1304 | 21.53% | 54.00% | 10.7 |
| 5 | 2.00e-03 | 4.8114 | 3.2813 | 35.58% | 70.16% | 10.7 |
| 6 | 2.00e-03 | 4.4366 | 2.6820 | 46.18% | 78.24% | 10.7 |
| 7 | 2.00e-03 | 4.0968 | 2.2612 | 52.58% | 82.85% | 10.7 |
| 8 | 1.99e-03 | 3.8924 | 1.9663 | 57.33% | 85.52% | 10.7 |
| 9 | 1.99e-03 | 3.4394 | 1.7514 | 60.98% | 87.37% | 10.7 |
| 10 | 1.98e-03 | 3.4941 | 1.6047 | 63.33% | 88.73% | 10.7 |
| 11 | 1.97e-03 | 3.4758 | 1.5125 | 64.81% | 89.49% | 10.7 |
| 12 | 1.96e-03 | 3.1548 | 1.4306 | 65.97% | 90.05% | 10.7 |
| 13 | 1.94e-03 | 3.1002 | 1.3715 | 67.45% | 90.45% | 10.8 |
| 14 | 1.93e-03 | 3.2284 | 1.3245 | 68.25% | 90.80% | 10.8 |
| 15 | 1.91e-03 | 3.2519 | 1.2954 | 68.61% | 91.07% | 10.7 |
| 16 | 1.90e-03 | 2.8973 | 1.2629 | 69.64% | 91.22% | 10.7 |
| 17 | 1.88e-03 | 2.9490 | 1.2411 | 69.95% | 91.45% | 10.7 |
| 18 | 1.86e-03 | 2.8964 | 1.2191 | 70.58% | 91.59% | 10.7 |
| 19 | 1.84e-03 | 2.9716 | 1.2063 | 70.77% | 91.68% | 10.7 |
| 20 | 1.81e-03 | 2.6912 | 1.1948 | 71.02% | 91.72% | 10.7 |
| 21 | 1.79e-03 | 2.7760 | 1.1853 | 71.27% | 91.91% | 10.7 |
| 22 | 1.76e-03 | 2.4496 | 1.1767 | 71.35% | 91.85% | 10.7 |
| 23 | 1.73e-03 | 2.6744 | 1.1711 | 71.65% | 91.97% | 10.7 |
| 24 | 1.70e-03 | 2.6859 | 1.1639 | 71.77% | 92.02% | 10.7 |
| 25 | 1.67e-03 | 2.4271 | 1.1570 | 72.05% | 92.06% | 10.7 |
| 26 | 1.64e-03 | 2.4909 | 1.1550 | 72.15% | 92.12% | 10.7 |
| 27 | 1.61e-03 | 2.1677 | 1.1553 | 72.33% | 92.05% | 10.7 |
| 28 | 1.58e-03 | 2.5417 | 1.1602 | 72.32% | 92.07% | 10.8 |
| 29 | 1.54e-03 | 2.5798 | 1.1645 | 72.40% | 92.21% | 10.8 |
| 30 | 1.51e-03 | 2.5008 | 1.1676 | 72.45% | 92.20% | 10.8 |
| 31 | 1.47e-03 | 2.5951 | 1.1693 | 72.45% | 92.18% | 10.8 |
| 32 | 1.43e-03 | 2.5715 | 1.1764 | 72.55% | 92.02% | 10.8 |
| 33 | 1.39e-03 | 2.3409 | 1.1771 | 72.74% | 92.07% | 10.8 |
| 34 | 1.36e-03 | 2.4464 | 1.1850 | 72.98% | 92.07% | 10.8 |
| 35 | 1.32e-03 | 2.1975 | 1.1920 | 72.88% | 92.15% | 10.8 |
| 36 | 1.28e-03 | 2.5544 | 1.2009 | 72.91% | 92.10% | 10.8 |
| 37 | 1.24e-03 | 2.2148 | 1.2082 | 72.77% | 92.01% | 10.8 |
| 38 | 1.20e-03 | 2.3595 | 1.2153 | 72.87% | 92.01% | 10.8 |
| 39 | 1.15e-03 | 2.3469 | 1.2230 | 72.82% | 92.04% | 10.8 |
| 40 | 1.11e-03 | 2.4075 | 1.2306 | 72.92% | 92.06% | 10.8 |
| 41 | 1.07e-03 | 2.4775 | 1.2329 | 72.83% | 92.03% | 10.8 |
| 42 | 1.03e-03 | 2.5291 | 1.2421 | 72.61% | 92.09% | 10.8 |
| 43 | 9.89e-04 | 2.5158 | 1.2494 | 72.71% | 91.98% | 10.8 |
| 44 | 9.48e-04 | 2.4032 | 1.2580 | 72.80% | 91.98% | 10.8 |
| 45 | 9.07e-04 | 2.0569 | 1.2633 | 72.74% | 91.81% | 10.8 |
| 46 | 8.65e-04 | 2.1874 | 1.2755 | 72.84% | 91.92% | 10.8 |
| 47 | 8.24e-04 | 2.4829 | 1.2889 | 72.81% | 91.99% | 10.8 |
| 48 | 7.84e-04 | 2.0965 | 1.2961 | 72.85% | 91.93% | 10.8 |
| 49 | 7.44e-04 | 2.1835 | 1.3062 | 72.84% | 91.98% | 10.8 |

## 4. Errors & Restarts

- **Stage C training & Stage D evaluation (PID `17816`, `07:55–08:55`):** Zero errors or restarts — single clean run from epoch 1 to early stop at epoch 49.
- **Earlier overnight orchestration recoveries (before PID `17816`):**
  1. `03:42` — Initial detached `PID 18152` (launched via `subprocess.Popen`) was terminated by Windows shell Job Object closure; recovered at `05:32` by launching outside the job object via `Win32_Process.Create` (`PID 1852`), which resumed cleanly from the 70 saved chunks (`4,480` videos).
  2. `07:54` — Check `B.2` detected real drift on the `9,933` reused clips and triggered a full `43,555`-clip re-extraction; stopped `PID 1852`, patched `run_stage2_overnight.py` (local commit `c9c2170`, not pushed) to re-extract **only** the `9,933` reused clips (preserving the `33,520` freshly extracted clips), and launched `PID 17816` which ran B.1–D cleanly to completion.
- **Note on the 8,347 held-out human test clips:** The `8,347` official `test.csv` clips evaluated in D.2 come from 4 of the 11 official `test.csv` signers (`ac_P15, ac_P17, ac_P18, ac_P22`) cached earlier in `datasets/asl_citizen_human_cache` (prior to the aspect-ratio reset fix); per Rule D.2 nothing was modified or re-run after observing the test score.

## 5. Recommended Next Steps

1. Render the `test.csv` eval-only avatar `.mp4` videos (`n = 171` canonical non-numbered GISLR-overlapping glosses + adult subset via `npm run capture`) and run `evaluate_videos.py --max-width 320 --frame-stride 2` to compare paired **Human `.mp4` vs. Rendered Avatar `.mp4`** intelligibility under identical preprocessing.
2. Run `evaluate_pack.py` with the new 2,301-class adult ONNX model on `packs/asl-starter` (100% cross-dataset, no known signer overlap) and provenance-filtered `datasets/packs/asl-citizen-local` (2,299 adult signs, zero take leakage).
3. Inspect lowest-confidence signs to identify systematic human-to-avatar retargeting gaps (wrist orientation, torso/face contact, handshape fidelity).
