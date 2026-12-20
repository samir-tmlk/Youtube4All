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
| Pack QC Top-1 Accuracy | **7.85%** (95% Wilson CI: 5.1%–11.9%) |
| Pack QC Top-5 Accuracy | **26.03%** (95% Wilson CI: 20.9%–31.9%) |
| Mean Target Confidence | **0.0463** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 207 | 9.18% | 28.99% | 0.0526 |
| `procedural` | 35 | 0.00% | 8.57% | 0.0093 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.787) | No |
| `BED` | `mocap_mediapipe` | 0.0000 | `FRUSTRATE` (0.947) | No |
| `CAN` | `mocap_mediapipe` | 0.0000 | `BALANCE` (0.328) | No |
| `COMPUTER` | `procedural` | 0.0000 | `PANTS` (0.141) | No |
| `FAST` | `mocap_mediapipe` | 0.0000 | `SATURDAY` (0.571) | No |
| `HIDE` | `mocap_mediapipe` | 0.0000 | `DELEGATE` (0.331) | No |
| `LAMP` | `mocap_mediapipe` | 0.0000 | `NOSE` (0.239) | No |
| `MAKE` | `mocap_mediapipe` | 0.0000 | `MILK` (0.323) | No |
| `NAPKIN` | `mocap_mediapipe` | 0.0000 | `CANDY` (0.075) | No |
| `WET` | `mocap_mediapipe` | 0.0000 | `SUNBATHE` (0.429) | No |
| `WORK` | `procedural` | 0.0000 | `KANGAROO` (0.429) | No |
| `BAD` | `mocap_mediapipe` | 0.0001 | `SLIDE` (0.236) | No |
| `BATH` | `mocap_mediapipe` | 0.0001 | `CANADA` (0.468) | No |
| `BEDROOM` | `mocap_mediapipe` | 0.0001 | `INVITE` (0.392) | No |
| `CARROT` | `mocap_mediapipe` | 0.0001 | `CANDY` (0.494) | No |
| `CHEEK` | `mocap_mediapipe` | 0.0001 | `PENNY` (0.048) | No |
| `CLEAN` | `mocap_mediapipe` | 0.0001 | `BLOUSE` (0.218) | No |
| `CLOSET` | `mocap_mediapipe` | 0.0001 | `GREECE` (0.082) | No |
| `DRAWER` | `mocap_mediapipe` | 0.0001 | `MILK` (0.111) | No |
| `DROP` | `mocap_mediapipe` | 0.0001 | `NOTYET` (0.125) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `ARM` | `HEARING` | 1 |
| `BED` | `FRUSTRATE` | 1 |
| `CAN` | `BALANCE` | 1 |
| `COMPUTER` | `PANTS` | 1 |
| `FAST` | `SATURDAY` | 1 |
| `HIDE` | `DELEGATE` | 1 |
| `LAMP` | `NOSE` | 1 |
| `MAKE` | `MILK` | 1 |
| `NAPKIN` | `CANDY` | 1 |
| `WET` | `SUNBATHE` | 1 |
| `WORK` | `KANGAROO` | 1 |
| `BAD` | `SLIDE` | 1 |
| `BATH` | `CANADA` | 1 |
| `BEDROOM` | `INVITE` | 1 |
| `CARROT` | `CANDY` | 1 |
