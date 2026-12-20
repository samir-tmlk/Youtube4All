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
| Pack QC Top-1 Accuracy | **43.27%** (95% Wilson CI: 36.1%–50.8%) |
| Pack QC Top-5 Accuracy | **77.78%** (95% Wilson CI: 71.0%–83.4%) |
| Mean Target Confidence | **0.2746** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 171 | 43.27% | 77.78% | 0.2746 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `AFTER` | `mocap_mediapipe` | 0.0002 | `WOOD` (0.539) | No |
| `UP` | `mocap_mediapipe` | 0.0004 | `PENNY` (0.548) | No |
| `ANIMAL` | `mocap_mediapipe` | 0.0010 | `NAILCLIPPER` (0.145) | No |
| `FACE` | `mocap_mediapipe` | 0.0012 | `HAIRDRYER` (0.343) | No |
| `ELEPHANT` | `mocap_mediapipe` | 0.0015 | `PIG` (0.105) | No |
| `THIRSTY` | `mocap_mediapipe` | 0.0016 | `SUCK` (0.291) | No |
| `HATE` | `mocap_mediapipe` | 0.0017 | `AMERICA` (0.111) | No |
| `SHOWER` | `mocap_mediapipe` | 0.0018 | `SUNBATHE` (0.782) | No |
| `BEFORE` | `mocap_mediapipe` | 0.0021 | `DOESNTMATTER` (0.294) | No |
| `STAIRS` | `mocap_mediapipe` | 0.0021 | `LIE` (0.124) | No |
| `BECAUSE` | `mocap_mediapipe` | 0.0025 | `BLACK` (0.123) | No |
| `BOOK` | `mocap_mediapipe` | 0.0033 | `OPENWALLET` (0.067) | No |
| `WILL` | `mocap_mediapipe` | 0.0036 | `COOL` (0.387) | No |
| `FINISH` | `mocap_mediapipe` | 0.0040 | `BALANCE` (0.355) | No |
| `JUMP` | `mocap_mediapipe` | 0.0040 | `FORK` (0.811) | No |
| `QUIET` | `mocap_mediapipe` | 0.0040 | `DIVIDE` (0.193) | No |
| `REFRIGERATOR` | `mocap_mediapipe` | 0.0045 | `MICROWAVE` (0.161) | No |
| `CLOSE` | `mocap_mediapipe` | 0.0048 | `PLAN` (0.051) | No |
| `CHAIR` | `mocap_mediapipe` | 0.0052 | `SALT` (0.667) | Yes |
| `HORSE` | `mocap_mediapipe` | 0.0053 | `BASKETBALL` (0.173) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `AFTER` | `WOOD` | 1 |
| `UP` | `PENNY` | 1 |
| `ANIMAL` | `NAILCLIPPER` | 1 |
| `FACE` | `HAIRDRYER` | 1 |
| `ELEPHANT` | `PIG` | 1 |
| `THIRSTY` | `SUCK` | 1 |
| `HATE` | `AMERICA` | 1 |
| `SHOWER` | `SUNBATHE` | 1 |
| `BEFORE` | `DOESNTMATTER` | 1 |
| `STAIRS` | `LIE` | 1 |
| `BECAUSE` | `BLACK` | 1 |
| `BOOK` | `OPENWALLET` | 1 |
| `WILL` | `COOL` | 1 |
| `FINISH` | `BALANCE` | 1 |
| `JUMP` | `FORK` | 1 |
