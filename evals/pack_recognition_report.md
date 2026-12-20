# Language Pack Sign Recognition QC Report — `asl-starter` *(Legacy v1 Circular Model)*

> **Warning — Circular v1 Evaluation:** This legacy report was generated with **`sign_recognizer_vrm.onnx`** (v1 250-class GISLR model trained on **VRM-retargeted** direct FK joints from the same GISLR recording pool, not raw human videos). The **88.35% Top-1** score is **circular / in-distribution retargeter-consistency QC only** — not a valid avatar intelligibility or generalization metric. For non-circular evaluation, use the **rendered `--view webcam` avatar video** scores from the human-trained models (`sign_recognizer_human_gislr.onnx` and `sign_recognizer_human_asl_citizen_2301.onnx`).

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-starter` |
| Total Clips Evaluated | 291 |
| Overlapping Recognizer Vocab Clips | 249 |
| Out-of-Vocab Clips | 42 |
| **Overall Top-1 Accuracy** | **88.35%** |
| **Overall Top-5 Accuracy** | **95.98%** |
| **Mean Target Confidence** | **0.7562** |
| Recognizer Unseen-Signer Test Top-1 | 44.19% |
| Recognizer Unseen-Signer Test Top-5 | 69.38% |
| ONNX Model Size | 8.42 MB |
| ONNX CPU Inference Latency | 3.23 ms/clip |

## 2. Breakdown by Clip Source (PopSign Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 249 | 88.35% | 95.98% | 0.7562 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 3. `X-17` 3-Bone Thumb-Fix Quantitative Ablation (`961d21a` vs `HEAD`)

Evaluated on the **exact same 249 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 13.65% | **88.35%** | **+74.70 pp** |
| Top-5 Accuracy | 28.92% | **95.98%** | **+67.06 pp** |
| Mean Target Confidence | 0.0780 | **0.7562** | **+0.6782** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+187 / -1** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |
| `NAP` | `HOT` (0.000) | `NAP` (0.989) | +0.9883 |
| `SNOW` | `HOT` (0.000) | `SNOW` (0.988) | +0.9875 |
| `PENNY` | `MOON` (0.002) | `PENNY` (0.987) | +0.9848 |
| `GIVE` | `MAD` (0.002) | `GIVE` (0.981) | +0.9787 |
| `DROP` | `TOUCH` (0.004) | `DROP` (0.982) | +0.9777 |
| `LATER` | `UNDERWEAR` (0.002) | `LATER` (0.976) | +0.9744 |
| `CHILD` | `RADIO` (0.004) | `CHILD` (0.975) | +0.9716 |
| `BROTHER` | `CAR` (0.000) | `BROTHER` (0.970) | +0.9702 |
| `QUIET` | `BALLOON` (0.002) | `QUIET` (0.971) | +0.9696 |
| `DOG` | `UNDERWEAR` (0.001) | `DOG` (0.968) | +0.9672 |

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
