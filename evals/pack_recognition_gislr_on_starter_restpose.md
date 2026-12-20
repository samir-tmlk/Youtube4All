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
| Pack QC Top-1 Accuracy | **55.82%** (95% Wilson CI: 49.6%–61.9%) |
| Pack QC Top-5 Accuracy | **83.53%** (95% Wilson CI: 78.4%–87.6%) |
| Mean Target Confidence | **0.4020** |

## 3. Breakdown by Clip Source (Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 249 | 55.82% | 83.53% | 0.4020 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 4. `X-17` 3-Bone Thumb-Fix QC Consistency Check (`961d21a` vs `6b30e84`)

Evaluated on the **exact same 249 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 12.85% | **46.18%** | **+33.33 pp** |
| Top-5 Accuracy | 26.10% | **73.09%** | **+46.99 pp** |
| Mean Target Confidence | 0.0719 | **0.3171** | **+0.2452** |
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
| `CAN` | `mocap_mediapipe` | 0.0006 | `NIGHT` (0.629) | No |
| `JEANS` | `mocap_mediapipe` | 0.0007 | `TV` (0.613) | No |
| `CAT` | `mocap_mediapipe` | 0.0009 | `HAIR` (0.850) | No |
| `FACE` | `mocap_mediapipe` | 0.0010 | `THINK` (0.344) | No |
| `MITTEN` | `mocap_mediapipe` | 0.0013 | `CAN` (0.742) | No |
| `WET` | `mocap_mediapipe` | 0.0015 | `WOLF` (0.937) | Yes |
| `OWL` | `mocap_mediapipe` | 0.0018 | `ELEPHANT` (0.783) | No |
| `SMILE` | `mocap_mediapipe` | 0.0018 | `MOUTH` (0.223) | No |
| `LIPS` | `mocap_mediapipe` | 0.0020 | `EYE` (0.736) | No |
| `MOUTH` | `mocap_mediapipe` | 0.0020 | `NOSE` (0.862) | No |
| `VACUUM` | `mocap_mediapipe` | 0.0021 | `TOY` (0.781) | No |
| `HAVETO` | `mocap_mediapipe` | 0.0022 | `POTTY` (0.156) | No |
| `HESHEIT` | `mocap_mediapipe` | 0.0023 | `RIDE` (0.153) | No |
| `TIME` | `mocap_mediapipe` | 0.0024 | `TABLE` (0.140) | No |
| `TIGER` | `mocap_mediapipe` | 0.0026 | `OUTSIDE` (0.243) | No |
| `BAD` | `mocap_mediapipe` | 0.0028 | `MAN` (0.745) | No |
| `SAD` | `mocap_mediapipe` | 0.0029 | `MORNING` (0.366) | No |
| `SLEEPY` | `mocap_mediapipe` | 0.0029 | `SHOWER` (0.557) | No |
| `CRY` | `mocap_mediapipe` | 0.0033 | `EYE` (0.468) | No |
| `PENCIL` | `mocap_mediapipe` | 0.0035 | `TV` (0.250) | No |

## 6. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `CAN` | `NIGHT` | 1 |
| `JEANS` | `TV` | 1 |
| `CAT` | `HAIR` | 1 |
| `FACE` | `THINK` | 1 |
| `MITTEN` | `CAN` | 1 |
| `WET` | `WOLF` | 1 |
| `OWL` | `ELEPHANT` | 1 |
| `SMILE` | `MOUTH` | 1 |
| `LIPS` | `EYE` | 1 |
| `MOUTH` | `NOSE` | 1 |
| `VACUUM` | `TOY` | 1 |
| `HAVETO` | `POTTY` | 1 |
| `HESHEIT` | `RIDE` | 1 |
| `TIME` | `TABLE` | 1 |
| `TIGER` | `OUTSIDE` | 1 |
