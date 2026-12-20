# Sign Recognition Evaluation Report — `asl-starter`

> **Evaluation scope:** In-Distribution Pack Readability QC (not an unseen-signer generalization score).
> The 249 `asl-starter` PopSign clips come from the same GISLR recording pool used during training; treat the **Signer-Disjoint Test Split** (or rendered `--view webcam` avatar videos evaluated by a human-trained model) as the headline generalization metric, and direct `.signclip.json` FK scores as an offline readability QC check.

## 1. Recognizer Reference Metrics

| Metric | Value |
| :--- | :--- |
| **Unseen-Signer Test Top-1 Accuracy** | **61.43%** |
| **Unseen-Signer Test Top-5 Accuracy** | **84.12%** |
| ONNX Model Size | 12.96 MB |
| ONNX CPU Inference Latency | 5.32 ms/clip |

## 2. Pack Readability QC Summary (Direct VRM FK Joints)

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-starter` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos; use `--view webcam` rendered videos as headline avatar score) |
| Total Clips Evaluated | 291 |
| Overlapping Recognizer Vocab Clips | 249 |
| Out-of-Vocab Clips | 42 |
| Pack QC Top-1 Accuracy | **55.42%** (95% Wilson CI: 49.2%–61.5%) |
| Pack QC Top-5 Accuracy | **82.73%** (95% Wilson CI: 77.5%–86.9%) |
| Mean Target Confidence | **0.4093** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 249 | 55.42% | 82.73% | 0.4093 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 4. `X-17` 3-Bone Thumb-Fix QC Consistency Check (`961d21a` vs `HEAD`)

Evaluated on the **exact same 249 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 12.85% | **55.42%** | **+42.57 pp** |
| Top-5 Accuracy | 26.10% | **82.73%** | **+56.63 pp** |
| Mean Target Confidence | 0.0719 | **0.4093** | **+0.3374** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+116 / -10** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |
| `NAP` | `CHEEK` (0.001) | `NAP` (0.974) | +0.9729 |
| `STAIRS` | `CHAIR` (0.004) | `STAIRS` (0.960) | +0.9559 |
| `JACKET` | `CHOCOLATE` (0.005) | `JACKET` (0.940) | +0.9345 |
| `CLEAN` | `STORY` (0.000) | `CLEAN` (0.933) | +0.9323 |
| `BLACK` | `LION` (0.002) | `BLACK` (0.921) | +0.9188 |
| `FIND` | `LOUD` (0.004) | `FIND` (0.913) | +0.9082 |
| `TALK` | `FINE` (0.003) | `TALK` (0.908) | +0.9054 |
| `OLD` | `POLICE` (0.004) | `OLD` (0.906) | +0.9023 |
| `YESTERDAY` | `RADIO` (0.010) | `YESTERDAY` (0.911) | +0.9014 |
| `GRASS` | `FINGER` (0.002) | `GRASS` (0.900) | +0.8988 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `CAN` | `mocap_mediapipe` | 0.0004 | `NIGHT` (0.641) | No |
| `JEANS` | `mocap_mediapipe` | 0.0005 | `TV` (0.679) | No |
| `CAT` | `mocap_mediapipe` | 0.0010 | `HAIR` (0.882) | No |
| `TOOTHBRUSH` | `mocap_mediapipe` | 0.0013 | `SMILE` (0.904) | No |
| `LAMP` | `mocap_mediapipe` | 0.0015 | `POLICE` (0.714) | No |
| `LISTEN` | `mocap_mediapipe` | 0.0017 | `TREE` (0.536) | No |
| `VACUUM` | `mocap_mediapipe` | 0.0017 | `TOY` (0.802) | No |
| `LIPS` | `mocap_mediapipe` | 0.0018 | `PENNY` (0.482) | No |
| `WOLF` | `mocap_mediapipe` | 0.0018 | `OUTSIDE` (0.888) | No |
| `NOT` | `mocap_mediapipe` | 0.0019 | `JACKET` (0.539) | No |
| `HAVETO` | `mocap_mediapipe` | 0.0020 | `POTTY` (0.273) | No |
| `MITTEN` | `mocap_mediapipe` | 0.0021 | `CAN` (0.654) | No |
| `HESHEIT` | `mocap_mediapipe` | 0.0022 | `TV` (0.307) | No |
| `SLEEPY` | `mocap_mediapipe` | 0.0022 | `SHOWER` (0.510) | No |
| `TOOTH` | `mocap_mediapipe` | 0.0022 | `EYE` (0.789) | No |
| `CRY` | `mocap_mediapipe` | 0.0026 | `HEAR` (0.392) | No |
| `HEN` | `mocap_mediapipe` | 0.0026 | `FALL` (0.794) | No |
| `ANIMAL` | `mocap_mediapipe` | 0.0027 | `BEFORE` (0.716) | Yes |
| `SAD` | `mocap_mediapipe` | 0.0029 | `MORNING` (0.437) | No |
| `CLOSET` | `mocap_mediapipe` | 0.0033 | `TIME` (0.130) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `CAN` | `NIGHT` | 1 |
| `JEANS` | `TV` | 1 |
| `CAT` | `HAIR` | 1 |
| `TOOTHBRUSH` | `SMILE` | 1 |
| `LAMP` | `POLICE` | 1 |
| `LISTEN` | `TREE` | 1 |
| `VACUUM` | `TOY` | 1 |
| `LIPS` | `PENNY` | 1 |
| `WOLF` | `OUTSIDE` | 1 |
| `NOT` | `JACKET` | 1 |
| `HAVETO` | `POTTY` | 1 |
| `MITTEN` | `CAN` | 1 |
| `HESHEIT` | `TV` | 1 |
| `SLEEPY` | `SHOWER` | 1 |
| `TOOTH` | `EYE` | 1 |
