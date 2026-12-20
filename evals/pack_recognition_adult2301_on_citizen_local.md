# Sign Recognition Evaluation Report — `asl-citizen-local`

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
| Pack ID | `asl-citizen-local` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos; use `--view webcam` rendered videos as headline avatar score) |
| Total Clips Evaluated | 2349 |
| Overlapping Recognizer Vocab Clips | 2300 |
| Out-of-Vocab Clips | 49 |
| Pack QC Top-1 Accuracy | **22.74%** (95% Wilson CI: 21.1%–24.5%) |
| Pack QC Top-5 Accuracy | **43.39%** (95% Wilson CI: 41.4%–45.4%) |
| Mean Target Confidence | **0.1045** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 2265 | 23.09% | 44.06% | 0.1061 |
| `procedural` | 35 | 0.00% | 0.00% | 0.0008 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `9OCLOCK` | `mocap_mediapipe` | 0.0000 | `CHURCH` (0.731) | No |
| `ANSWER` | `procedural` | 0.0000 | `LANGUAGE` (0.575) | No |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.452) | No |
| `BASKET` | `mocap_mediapipe` | 0.0000 | `CHARACTER` (0.045) | No |
| `BATTERY` | `mocap_mediapipe` | 0.0000 | `SCARED` (0.070) | No |
| `BED` | `mocap_mediapipe` | 0.0000 | `FRUSTRATE` (0.409) | No |
| `BEND` | `mocap_mediapipe` | 0.0000 | `ENVELOPE` (0.099) | No |
| `BERRY` | `mocap_mediapipe` | 0.0000 | `BADGE` (0.114) | No |
| `CAN` | `mocap_mediapipe` | 0.0000 | `BALANCE` (0.290) | No |
| `CARDS` | `mocap_mediapipe` | 0.0000 | `BATH` (0.064) | No |
| `CARVE` | `mocap_mediapipe` | 0.0000 | `CLOCK` (0.095) | No |
| `CHANGE` | `mocap_mediapipe` | 0.0000 | `BADGE` (0.132) | No |
| `CHAT` | `mocap_mediapipe` | 0.0000 | `CERTIFICATE` (0.153) | No |
| `COFFEE` | `mocap_mediapipe` | 0.0000 | `BADGE` (0.058) | No |
| `COUNTRY` | `mocap_mediapipe` | 0.0000 | `FALL` (0.336) | No |
| `CREWCUT` | `mocap_mediapipe` | 0.0000 | `CLOCK` (0.194) | No |
| `DECLINE` | `mocap_mediapipe` | 0.0000 | `CHURCH` (0.208) | No |
| `DISTRACTED` | `mocap_mediapipe` | 0.0000 | `NOTHING` (0.564) | No |
| `DRIVE` | `mocap_mediapipe` | 0.0000 | `ANGRY` (0.112) | No |
| `EAT` | `mocap_mediapipe` | 0.0000 | `OVERLOOK` (0.141) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `9OCLOCK` | `CHURCH` | 1 |
| `ANSWER` | `LANGUAGE` | 1 |
| `ARM` | `HEARING` | 1 |
| `BASKET` | `CHARACTER` | 1 |
| `BATTERY` | `SCARED` | 1 |
| `BED` | `FRUSTRATE` | 1 |
| `BEND` | `ENVELOPE` | 1 |
| `BERRY` | `BADGE` | 1 |
| `CAN` | `BALANCE` | 1 |
| `CARDS` | `BATH` | 1 |
| `CARVE` | `CLOCK` | 1 |
| `CHANGE` | `BADGE` | 1 |
| `CHAT` | `CERTIFICATE` | 1 |
| `COFFEE` | `BADGE` | 1 |
| `COUNTRY` | `FALL` | 1 |
