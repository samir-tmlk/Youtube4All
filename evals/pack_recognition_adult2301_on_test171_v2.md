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
| Pack QC Top-1 Accuracy | **46.78%** (95% Wilson CI: 39.5%–54.2%) |
| Pack QC Top-5 Accuracy | **79.53%** (95% Wilson CI: 72.9%–84.9%) |
| Mean Target Confidence | **0.2691** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 171 | 46.78% | 79.53% | 0.2691 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `UP` | `mocap_mediapipe` | 0.0001 | `PENNY` (0.665) | No |
| `AFTER` | `mocap_mediapipe` | 0.0002 | `WOOD` (0.528) | No |
| `ANIMAL` | `mocap_mediapipe` | 0.0010 | `NAILCLIPPER` (0.144) | No |
| `HIDE` | `mocap_mediapipe` | 0.0010 | `NETWORK` (0.047) | No |
| `ELEPHANT` | `mocap_mediapipe` | 0.0012 | `PIG` (0.226) | No |
| `BECAUSE` | `mocap_mediapipe` | 0.0018 | `BLACK` (0.130) | No |
| `BEFORE` | `mocap_mediapipe` | 0.0019 | `DOESNTMATTER` (0.283) | No |
| `STAIRS` | `mocap_mediapipe` | 0.0022 | `TWINS` (0.148) | No |
| `SAD` | `mocap_mediapipe` | 0.0025 | `HARMONICA` (0.599) | No |
| `FACE` | `mocap_mediapipe` | 0.0026 | `FAULT` (0.275) | No |
| `SHOWER` | `mocap_mediapipe` | 0.0026 | `SUNBATHE` (0.788) | No |
| `HORSE` | `mocap_mediapipe` | 0.0028 | `BASKETBALL` (0.181) | No |
| `CLOSE` | `mocap_mediapipe` | 0.0034 | `PLAN` (0.062) | No |
| `THIRSTY` | `mocap_mediapipe` | 0.0039 | `SUCK` (0.280) | No |
| `QUIET` | `mocap_mediapipe` | 0.0045 | `SAXOPHONE` (0.200) | No |
| `REFRIGERATOR` | `mocap_mediapipe` | 0.0046 | `MICROWAVE` (0.157) | No |
| `ZIPPER` | `mocap_mediapipe` | 0.0058 | `IRON` (0.172) | No |
| `BOOK` | `mocap_mediapipe` | 0.0060 | `OPENWALLET` (0.072) | No |
| `ALL` | `mocap_mediapipe` | 0.0074 | `SMILE` (0.068) | No |
| `FISH` | `mocap_mediapipe` | 0.0080 | `STRANGLE` (0.314) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `UP` | `PENNY` | 1 |
| `AFTER` | `WOOD` | 1 |
| `ANIMAL` | `NAILCLIPPER` | 1 |
| `HIDE` | `NETWORK` | 1 |
| `ELEPHANT` | `PIG` | 1 |
| `BECAUSE` | `BLACK` | 1 |
| `BEFORE` | `DOESNTMATTER` | 1 |
| `STAIRS` | `TWINS` | 1 |
| `SAD` | `HARMONICA` | 1 |
| `FACE` | `FAULT` | 1 |
| `SHOWER` | `SUNBATHE` | 1 |
| `HORSE` | `BASKETBALL` | 1 |
| `CLOSE` | `PLAN` | 1 |
| `THIRSTY` | `SUCK` | 1 |
| `QUIET` | `SAXOPHONE` | 1 |
