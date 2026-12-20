# Sign Recognition Evaluation Report — `asl-citizen-test171-eval-v2`

> **Evaluation scope:** Cross-Dataset Generalization (ASL Citizen shared vocab, unseen dataset).

## 1. Recognizer Reference Metrics

| Metric | Value |
| :--- | :--- |
| **Unseen-Signer Val Top-1 Accuracy** | **72.98%** |
| **Unseen-Signer Val Top-5 Accuracy** | **92.07%** |
| ONNX Model Size | 14.97 MB |
| ONNX CPU Inference Latency | 5.38 ms/clip |

## 2. Cross-Dataset Shared-Vocabulary Generalization (Direct VRM FK Joints)

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-citizen-test171-eval-v2` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos; use `--view webcam` rendered videos as headline avatar score) |
| Total Clips Evaluated | 171 |
| Overlapping Recognizer Vocab Clips | 171 |
| Out-of-Vocab Clips | 0 |
| Pack QC Top-1 Accuracy | **48.54%** (95% Wilson CI: 41.2%–56.0%) |
| Pack QC Top-5 Accuracy | **77.19%** (95% Wilson CI: 70.3%–82.8%) |
| Mean Target Confidence | **0.2939** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 171 | 48.54% | 77.19% | 0.2939 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `UP` | `mocap_mediapipe` | 0.0001 | `PENNY` (0.799) | No |
| `AFTER` | `mocap_mediapipe` | 0.0002 | `WOOD` (0.424) | No |
| `HATE` | `mocap_mediapipe` | 0.0002 | `WRESTLE` (0.106) | No |
| `THIRSTY` | `mocap_mediapipe` | 0.0002 | `GLASS` (0.194) | No |
| `BECAUSE` | `mocap_mediapipe` | 0.0013 | `SCARMEMORY` (0.036) | No |
| `SHOWER` | `mocap_mediapipe` | 0.0014 | `SUNBATHE` (0.890) | No |
| `BEFORE` | `mocap_mediapipe` | 0.0016 | `DOESNTMATTER` (0.299) | No |
| `SAD` | `mocap_mediapipe` | 0.0017 | `HARMONICA` (0.615) | No |
| `STAIRS` | `mocap_mediapipe` | 0.0022 | `PIG` (0.198) | No |
| `FACE` | `mocap_mediapipe` | 0.0033 | `FAULT` (0.635) | No |
| `ELEPHANT` | `mocap_mediapipe` | 0.0034 | `PIG` (0.119) | No |
| `REFRIGERATOR` | `mocap_mediapipe` | 0.0035 | `SWEATSHIRT` (0.098) | No |
| `WHO` | `mocap_mediapipe` | 0.0036 | `SNEEZE` (0.119) | No |
| `CLOSE` | `mocap_mediapipe` | 0.0041 | `CHEAP` (0.072) | No |
| `NOT` | `mocap_mediapipe` | 0.0043 | `MAGNIFY` (0.387) | No |
| `BUG` | `mocap_mediapipe` | 0.0049 | `GUM` (0.340) | No |
| `JUMP` | `mocap_mediapipe` | 0.0049 | `FORK` (0.638) | No |
| `MAKE` | `mocap_mediapipe` | 0.0051 | `CREATE` (0.288) | No |
| `ALL` | `mocap_mediapipe` | 0.0054 | `ARRIVE` (0.068) | No |
| `ANIMAL` | `mocap_mediapipe` | 0.0061 | `NAILCLIPPER` (0.099) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `UP` | `PENNY` | 1 |
| `AFTER` | `WOOD` | 1 |
| `HATE` | `WRESTLE` | 1 |
| `THIRSTY` | `GLASS` | 1 |
| `BECAUSE` | `SCARMEMORY` | 1 |
| `SHOWER` | `SUNBATHE` | 1 |
| `BEFORE` | `DOESNTMATTER` | 1 |
| `SAD` | `HARMONICA` | 1 |
| `STAIRS` | `PIG` | 1 |
| `FACE` | `FAULT` | 1 |
| `ELEPHANT` | `PIG` | 1 |
| `REFRIGERATOR` | `SWEATSHIRT` | 1 |
| `WHO` | `SNEEZE` | 1 |
| `CLOSE` | `CHEAP` | 1 |
| `NOT` | `MAGNIFY` | 1 |
