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
| Pack QC Top-5 Accuracy | **24.79%** (95% Wilson CI: 19.8%–30.6%) |
| Mean Target Confidence | **0.0509** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 207 | 9.66% | 27.54% | 0.0579 |
| `procedural` | 35 | 0.00% | 8.57% | 0.0093 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.886) | No |
| `BATH` | `mocap_mediapipe` | 0.0000 | `CANADA` (0.624) | No |
| `BED` | `mocap_mediapipe` | 0.0000 | `FRUSTRATE` (0.676) | No |
| `CAN` | `mocap_mediapipe` | 0.0000 | `BALANCE` (0.123) | No |
| `COMPUTER` | `procedural` | 0.0000 | `PANTS` (0.141) | No |
| `DROP` | `mocap_mediapipe` | 0.0000 | `STAPLER` (0.060) | No |
| `FAST` | `mocap_mediapipe` | 0.0000 | `SATURDAY` (0.546) | No |
| `HAIR` | `mocap_mediapipe` | 0.0000 | `HATBRIM` (0.479) | No |
| `HIDE` | `mocap_mediapipe` | 0.0000 | `SELF` (0.151) | No |
| `LAMP` | `mocap_mediapipe` | 0.0000 | `NOSE` (0.328) | No |
| `MAKE` | `mocap_mediapipe` | 0.0000 | `MILK` (0.377) | No |
| `NAPKIN` | `mocap_mediapipe` | 0.0000 | `CANDY` (0.111) | No |
| `WORK` | `procedural` | 0.0000 | `KANGAROO` (0.429) | No |
| `CAR` | `mocap_mediapipe` | 0.0001 | `DONKEY` (0.192) | No |
| `CARROT` | `mocap_mediapipe` | 0.0001 | `CORN` (0.680) | No |
| `CHEEK` | `mocap_mediapipe` | 0.0001 | `HEADACHE` (0.121) | No |
| `DRAWER` | `mocap_mediapipe` | 0.0001 | `FLIPSWITCH` (0.168) | No |
| `FRIEND` | `procedural` | 0.0001 | `SOCIAL` (0.181) | No |
| `GIFT` | `mocap_mediapipe` | 0.0001 | `GARLIC` (0.099) | No |
| `HEAR` | `mocap_mediapipe` | 0.0001 | `BALANCE` (0.070) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `ARM` | `HEARING` | 1 |
| `BATH` | `CANADA` | 1 |
| `BED` | `FRUSTRATE` | 1 |
| `CAN` | `BALANCE` | 1 |
| `COMPUTER` | `PANTS` | 1 |
| `DROP` | `STAPLER` | 1 |
| `FAST` | `SATURDAY` | 1 |
| `HAIR` | `HATBRIM` | 1 |
| `HIDE` | `SELF` | 1 |
| `LAMP` | `NOSE` | 1 |
| `MAKE` | `MILK` | 1 |
| `NAPKIN` | `CANDY` | 1 |
| `WORK` | `KANGAROO` | 1 |
| `CAR` | `DONKEY` | 1 |
| `CARROT` | `CORN` | 1 |
