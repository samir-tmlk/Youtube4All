# Sign Recognition Evaluation Report — `asl-starter`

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
| Pack ID | `asl-starter` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos; use `--view webcam` rendered videos as headline avatar score) |
| Total Clips Evaluated | 291 |
| Overlapping Recognizer Vocab Clips | 242 |
| Out-of-Vocab Clips | 49 |
| Pack QC Top-1 Accuracy | **8.26%** (95% Wilson CI: 5.4%–12.4%) |
| Pack QC Top-5 Accuracy | **23.97%** (95% Wilson CI: 19.0%–29.7%) |
| Mean Target Confidence | **0.0544** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 207 | 9.66% | 26.57% | 0.0620 |
| `procedural` | 35 | 0.00% | 8.57% | 0.0093 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.890) | No |
| `BATH` | `mocap_mediapipe` | 0.0000 | `CANADA` (0.629) | No |
| `BED` | `mocap_mediapipe` | 0.0000 | `FRUSTRATE` (0.916) | No |
| `COMPUTER` | `procedural` | 0.0000 | `PANTS` (0.141) | No |
| `FAST` | `mocap_mediapipe` | 0.0000 | `SATURDAY` (0.542) | No |
| `HAIR` | `mocap_mediapipe` | 0.0000 | `HATBRIM` (0.412) | No |
| `HIDE` | `mocap_mediapipe` | 0.0000 | `SELF` (0.173) | No |
| `LAMP` | `mocap_mediapipe` | 0.0000 | `NOSE` (0.321) | No |
| `MAKE` | `mocap_mediapipe` | 0.0000 | `MILK` (0.367) | No |
| `NAPKIN` | `mocap_mediapipe` | 0.0000 | `CANDY` (0.219) | No |
| `WORK` | `procedural` | 0.0000 | `KANGAROO` (0.429) | No |
| `CAN` | `mocap_mediapipe` | 0.0001 | `SWIM` (0.158) | No |
| `CARROT` | `mocap_mediapipe` | 0.0001 | `CORN` (0.530) | No |
| `CHEEK` | `mocap_mediapipe` | 0.0001 | `HAT` (0.055) | No |
| `DRAWER` | `mocap_mediapipe` | 0.0001 | `FLIPSWITCH` (0.139) | No |
| `DROP` | `mocap_mediapipe` | 0.0001 | `STAPLER` (0.131) | No |
| `FRIEND` | `procedural` | 0.0001 | `SOCIAL` (0.181) | No |
| `GIFT` | `mocap_mediapipe` | 0.0001 | `DRAGON` (0.112) | No |
| `HEAR` | `mocap_mediapipe` | 0.0001 | `BALANCE` (0.299) | No |
| `HEN` | `mocap_mediapipe` | 0.0001 | `VERB` (0.235) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `ARM` | `HEARING` | 1 |
| `BATH` | `CANADA` | 1 |
| `BED` | `FRUSTRATE` | 1 |
| `COMPUTER` | `PANTS` | 1 |
| `FAST` | `SATURDAY` | 1 |
| `HAIR` | `HATBRIM` | 1 |
| `HIDE` | `SELF` | 1 |
| `LAMP` | `NOSE` | 1 |
| `MAKE` | `MILK` | 1 |
| `NAPKIN` | `CANDY` | 1 |
| `WORK` | `KANGAROO` | 1 |
| `CAN` | `SWIM` | 1 |
| `CARROT` | `CORN` | 1 |
| `CHEEK` | `HAT` | 1 |
| `DRAWER` | `FLIPSWITCH` | 1 |
