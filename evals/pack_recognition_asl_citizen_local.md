# Language Pack Sign Recognition QC Report — `asl-citizen-local` *(Legacy v1 Circular Model)*

> **Warning — Circular v1 Evaluation:** This legacy report was generated with **`sign_recognizer_vrm.onnx`** (v1 250-class GISLR model trained on **VRM-retargeted** direct FK joints, not raw human poses). Furthermore, the 250 overlapping clips in `asl-citizen-local` come largely from the merged PopSign starter pool seen during v1 training. The **88.40% Top-1** score is **circular / in-distribution retargeter-consistency QC only** — not a valid avatar intelligibility or generalization metric. For non-circular evaluation, use the **rendered `--view webcam` avatar video** scores from the human-trained models (`sign_recognizer_human_asl_citizen_2301.onnx` and `sign_recognizer_human_gislr.onnx`).

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-citizen-local` |
| Total Clips Evaluated | 2349 |
| Overlapping Recognizer Vocab Clips | 250 |
| Out-of-Vocab Clips | 2099 |
| **Overall Top-1 Accuracy** | **88.40%** |
| **Overall Top-5 Accuracy** | **96.00%** |
| **Mean Target Confidence** | **0.7533** |
| Recognizer Unseen-Signer Test Top-1 | 44.19% |
| Recognizer Unseen-Signer Test Top-5 | 69.38% |
| ONNX Model Size | 8.42 MB |
| ONNX CPU Inference Latency | 3.23 ms/clip |

## 2. Breakdown by Clip Source (PopSign Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 250 | 88.40% | 96.00% | 0.7533 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 4. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `JEANS` | `mocap_mediapipe` | 0.0002 | `TV` (0.694) | No |
| `CAT` | `mocap_mediapipe` | 0.0015 | `HAIR` (0.888) | No |
| `HESHEIT` | `mocap_mediapipe` | 0.0035 | `PAJAMAS` (0.420) | No |
| `BOAT` | `mocap_mediapipe` | 0.0043 | `OPEN` (0.804) | Yes |
| `CRY` | `mocap_mediapipe` | 0.0045 | `TOOTH` (0.300) | No |
| `SLEEPY` | `mocap_mediapipe` | 0.0046 | `OUTSIDE` (0.496) | No |
| `FISH` | `mocap_mediapipe` | 0.0094 | `MOM` (0.690) | Yes |
| `PERSON` | `mocap_mediapipe` | 0.0108 | `HORSE` (0.172) | No |
| `WET` | `mocap_mediapipe` | 0.0126 | `FARM` (0.209) | No |
| `BESIDE` | `mocap_mediapipe` | 0.0132 | `BAD` (0.272) | No |
| `RAIN` | `mocap_mediapipe` | 0.0148 | `CLOUD` (0.863) | Yes |
| `NAPKIN` | `mocap_mediapipe` | 0.0153 | `EVERY` (0.359) | Yes |
| `OWIE` | `mocap_mediapipe` | 0.0156 | `TOOTHBRUSH` (0.231) | No |
| `ON` | `mocap_mediapipe` | 0.0219 | `ARM` (0.300) | No |
| `GO` | `mocap_mediapipe` | 0.0234 | `WOLF` (0.419) | Yes |
| `TOUCH` | `mocap_mediapipe` | 0.0344 | `YUCKY` (0.638) | Yes |
| `FINE` | `mocap_mediapipe` | 0.0362 | `NOISY` (0.126) | Yes |
| `HORSE` | `mocap_mediapipe` | 0.0710 | `DONKEY` (0.837) | Yes |
| `ANIMAL` | `mocap_mediapipe` | 0.1047 | `HAVE` (0.708) | Yes |
| `ANOTHER` | `mocap_mediapipe` | 0.1075 | `SHOE` (0.215) | Yes |

## 5. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `JEANS` | `TV` | 1 |
| `CAT` | `HAIR` | 1 |
| `HESHEIT` | `PAJAMAS` | 1 |
| `BOAT` | `OPEN` | 1 |
| `CRY` | `TOOTH` | 1 |
| `SLEEPY` | `OUTSIDE` | 1 |
| `FISH` | `MOM` | 1 |
| `PERSON` | `HORSE` | 1 |
| `WET` | `FARM` | 1 |
| `BESIDE` | `BAD` | 1 |
| `RAIN` | `CLOUD` | 1 |
| `NAPKIN` | `EVERY` | 1 |
| `OWIE` | `TOOTHBRUSH` | 1 |
| `ON` | `ARM` | 1 |
| `GO` | `WOLF` | 1 |
