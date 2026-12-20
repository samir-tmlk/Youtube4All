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
| Pack QC Top-1 Accuracy | **49.12%** (95% Wilson CI: 41.7%–56.5%) |
| Pack QC Top-5 Accuracy | **77.19%** (95% Wilson CI: 70.3%–82.8%) |
| Mean Target Confidence | **0.3004** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 171 | 49.12% | 77.19% | 0.3004 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `UP` | `mocap_mediapipe` | 0.0001 | `PENNY` (0.750) | No |
| `AFTER` | `mocap_mediapipe` | 0.0002 | `WOOD` (0.424) | No |
| `THIRSTY` | `mocap_mediapipe` | 0.0002 | `SUCK` (0.251) | No |
| `BEFORE` | `mocap_mediapipe` | 0.0008 | `DOESNTMATTER` (0.215) | No |
| `BECAUSE` | `mocap_mediapipe` | 0.0013 | `SCARMEMORY` (0.036) | No |
| `PENCIL` | `mocap_mediapipe` | 0.0022 | `PRIEST` (0.080) | No |
| `HATE` | `mocap_mediapipe` | 0.0023 | `WRESTLE` (0.065) | No |
| `QUIET` | `mocap_mediapipe` | 0.0024 | `DIVIDE` (0.431) | No |
| `SAD` | `mocap_mediapipe` | 0.0026 | `HARMONICA` (0.428) | No |
| `HORSE` | `mocap_mediapipe` | 0.0029 | `BASKETBALL` (0.577) | No |
| `ELEPHANT` | `mocap_mediapipe` | 0.0030 | `BOTTOM` (0.104) | No |
| `FACE` | `mocap_mediapipe` | 0.0033 | `FAULT` (0.635) | No |
| `STAIRS` | `mocap_mediapipe` | 0.0041 | `TWINS` (0.194) | No |
| `CHAIR` | `mocap_mediapipe` | 0.0042 | `SALT` (0.537) | No |
| `CLOSE` | `mocap_mediapipe` | 0.0044 | `CHEAP` (0.072) | No |
| `BUG` | `mocap_mediapipe` | 0.0049 | `GUM` (0.340) | No |
| `ALL` | `mocap_mediapipe` | 0.0053 | `ARRIVE` (0.075) | No |
| `MAKE` | `mocap_mediapipe` | 0.0059 | `CREATE` (0.253) | No |
| `ANIMAL` | `mocap_mediapipe` | 0.0061 | `NAILCLIPPER` (0.099) | No |
| `REFRIGERATOR` | `mocap_mediapipe` | 0.0061 | `MICROWAVE` (0.114) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `UP` | `PENNY` | 1 |
| `AFTER` | `WOOD` | 1 |
| `THIRSTY` | `SUCK` | 1 |
| `BEFORE` | `DOESNTMATTER` | 1 |
| `BECAUSE` | `SCARMEMORY` | 1 |
| `PENCIL` | `PRIEST` | 1 |
| `HATE` | `WRESTLE` | 1 |
| `QUIET` | `DIVIDE` | 1 |
| `SAD` | `HARMONICA` | 1 |
| `HORSE` | `BASKETBALL` | 1 |
| `ELEPHANT` | `BOTTOM` | 1 |
| `FACE` | `FAULT` | 1 |
| `STAIRS` | `TWINS` | 1 |
| `CHAIR` | `SALT` | 1 |
| `CLOSE` | `CHEAP` | 1 |
