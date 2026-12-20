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
| Pack QC Top-1 Accuracy | **7.44%** (95% Wilson CI: 4.8%–11.5%) |
| Pack QC Top-5 Accuracy | **17.36%** (95% Wilson CI: 13.1%–22.6%) |
| Mean Target Confidence | **0.0376** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 207 | 8.70% | 18.84% | 0.0424 |
| `procedural` | 35 | 0.00% | 8.57% | 0.0093 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.452) | No |
| `BED` | `mocap_mediapipe` | 0.0000 | `FRUSTRATE` (0.409) | No |
| `CAN` | `mocap_mediapipe` | 0.0000 | `BALANCE` (0.290) | No |
| `COMPUTER` | `procedural` | 0.0000 | `PANTS` (0.141) | No |
| `FAST` | `mocap_mediapipe` | 0.0000 | `SATURDAY` (0.655) | No |
| `HATE` | `mocap_mediapipe` | 0.0000 | `FORFEIT` (0.381) | No |
| `HIDE` | `mocap_mediapipe` | 0.0000 | `DELEGATE` (0.747) | No |
| `LAMP` | `mocap_mediapipe` | 0.0000 | `MOUTH` (0.335) | No |
| `NAPKIN` | `mocap_mediapipe` | 0.0000 | `GUILLOTINE` (0.197) | No |
| `ROOM` | `mocap_mediapipe` | 0.0000 | `TIMETOTIME` (0.404) | No |
| `TREE` | `mocap_mediapipe` | 0.0000 | `CHILD` (0.239) | No |
| `WATER` | `mocap_mediapipe` | 0.0000 | `BANK` (0.079) | No |
| `WET` | `mocap_mediapipe` | 0.0000 | `VOLUNTEER` (0.588) | No |
| `WORK` | `procedural` | 0.0000 | `KANGAROO` (0.429) | No |
| `AFTER` | `mocap_mediapipe` | 0.0001 | `FORFEIT` (0.562) | No |
| `BAD` | `mocap_mediapipe` | 0.0001 | `GROWUP` (0.306) | No |
| `BATH` | `mocap_mediapipe` | 0.0001 | `CANADA` (0.661) | No |
| `BEFORE` | `mocap_mediapipe` | 0.0001 | `GUILLOTINE` (0.336) | No |
| `CARROT` | `mocap_mediapipe` | 0.0001 | `ACCENT` (0.384) | No |
| `CHEEK` | `mocap_mediapipe` | 0.0001 | `HAT` (0.027) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `ARM` | `HEARING` | 1 |
| `BED` | `FRUSTRATE` | 1 |
| `CAN` | `BALANCE` | 1 |
| `COMPUTER` | `PANTS` | 1 |
| `FAST` | `SATURDAY` | 1 |
| `HATE` | `FORFEIT` | 1 |
| `HIDE` | `DELEGATE` | 1 |
| `LAMP` | `MOUTH` | 1 |
| `NAPKIN` | `GUILLOTINE` | 1 |
| `ROOM` | `TIMETOTIME` | 1 |
| `TREE` | `CHILD` | 1 |
| `WATER` | `BANK` | 1 |
| `WET` | `VOLUNTEER` | 1 |
| `WORK` | `KANGAROO` | 1 |
| `AFTER` | `FORFEIT` | 1 |
