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
| Pack QC Top-1 Accuracy | **46.18%** (95% Wilson CI: 40.1%–52.4%) |
| Pack QC Top-5 Accuracy | **73.09%** (95% Wilson CI: 67.3%–78.2%) |
| Mean Target Confidence | **0.3195** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 249 | 46.18% | 73.09% | 0.3195 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 4. `X-17` 3-Bone Thumb-Fix QC Consistency Check (`961d21a` vs `HEAD`)

Evaluated on the **exact same 249 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 12.85% | **46.18%** | **+33.33 pp** |
| Top-5 Accuracy | 26.10% | **73.09%** | **+46.99 pp** |
| Mean Target Confidence | 0.0719 | **0.3195** | **+0.2476** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+93 / -10** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |
| `HELICOPTER` | `RADIO` (0.001) | `HELICOPTER` (0.951) | +0.9507 |
| `CLEAN` | `STORY` (0.000) | `CLEAN` (0.943) | +0.9430 |
| `JACKET` | `CHOCOLATE` (0.005) | `JACKET` (0.939) | +0.9341 |
| `PAJAMAS` | `NOW` (0.004) | `PAJAMAS` (0.913) | +0.9096 |
| `FIND` | `LOUD` (0.004) | `FIND` (0.909) | +0.9048 |
| `TV` | `NO` (0.002) | `TV` (0.903) | +0.9019 |
| `OLD` | `POLICE` (0.004) | `OLD` (0.897) | +0.8933 |
| `IF` | `SHIRT` (0.028) | `IF` (0.910) | +0.8813 |
| `NAP` | `CHEEK` (0.001) | `NAP` (0.882) | +0.8813 |
| `GIVE` | `THERE` (0.001) | `GIVE` (0.880) | +0.8790 |

## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `CAN` | `mocap_mediapipe` | 0.0003 | `NIGHT` (0.834) | No |
| `DAD` | `mocap_mediapipe` | 0.0003 | `TREE` (0.482) | No |
| `JEANS` | `mocap_mediapipe` | 0.0003 | `TV` (0.709) | No |
| `LAMP` | `mocap_mediapipe` | 0.0003 | `TONGUE` (0.541) | No |
| `GLASSWINDOW` | `mocap_mediapipe` | 0.0004 | `EYE` (0.882) | No |
| `WET` | `mocap_mediapipe` | 0.0006 | `OUTSIDE` (0.651) | No |
| `WOLF` | `mocap_mediapipe` | 0.0006 | `OUTSIDE` (0.924) | No |
| `HEN` | `mocap_mediapipe` | 0.0007 | `FALL` (0.646) | No |
| `GOOSE` | `mocap_mediapipe` | 0.0010 | `NIGHT` (0.879) | No |
| `LIPS` | `mocap_mediapipe` | 0.0010 | `EYE` (0.800) | No |
| `CAT` | `mocap_mediapipe` | 0.0011 | `HAIR` (0.872) | Yes |
| `PENCIL` | `mocap_mediapipe` | 0.0011 | `TV` (0.408) | No |
| `SUN` | `mocap_mediapipe` | 0.0014 | `OUTSIDE` (0.859) | No |
| `OWL` | `mocap_mediapipe` | 0.0015 | `HELICOPTER` (0.754) | No |
| `SMILE` | `mocap_mediapipe` | 0.0015 | `MOUTH` (0.542) | No |
| `TIGER` | `mocap_mediapipe` | 0.0015 | `OUTSIDE` (0.161) | No |
| `MITTEN` | `mocap_mediapipe` | 0.0016 | `CAN` (0.473) | No |
| `NOT` | `mocap_mediapipe` | 0.0016 | `JACKET` (0.788) | No |
| `SAD` | `mocap_mediapipe` | 0.0016 | `TREE` (0.220) | No |
| `SLEEPY` | `mocap_mediapipe` | 0.0016 | `OUTSIDE` (0.422) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `CAN` | `NIGHT` | 1 |
| `DAD` | `TREE` | 1 |
| `JEANS` | `TV` | 1 |
| `LAMP` | `TONGUE` | 1 |
| `GLASSWINDOW` | `EYE` | 1 |
| `WET` | `OUTSIDE` | 1 |
| `WOLF` | `OUTSIDE` | 1 |
| `HEN` | `FALL` | 1 |
| `GOOSE` | `NIGHT` | 1 |
| `LIPS` | `EYE` | 1 |
| `CAT` | `HAIR` | 1 |
| `PENCIL` | `TV` | 1 |
| `SUN` | `OUTSIDE` | 1 |
| `OWL` | `HELICOPTER` | 1 |
| `SMILE` | `MOUTH` | 1 |
