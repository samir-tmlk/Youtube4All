# Language Pack Sign Recognition QC Report — `asl-starter`

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-starter` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos) |
| Total Clips Evaluated | 291 |
| Overlapping Recognizer Vocab Clips | 249 |
| Out-of-Vocab Clips | 42 |
| **Overall Top-1 Accuracy** | **44.18%** (95% Wilson CI: 38.1%–50.4%) |
| **Overall Top-5 Accuracy** | **74.70%** (95% Wilson CI: 69.0%–79.7%) |
| **Mean Target Confidence** | **0.3122** |
| Recognizer Unseen-Signer Test Top-1 | 61.43% |
| Recognizer Unseen-Signer Test Top-5 | 84.12% |
| ONNX Model Size | 12.96 MB |
| ONNX CPU Inference Latency | 5.32 ms/clip |

## 2. Breakdown by Clip Source (PopSign Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 249 | 44.18% | 74.70% | 0.3122 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 3. `X-17` 3-Bone Thumb-Fix Quantitative Ablation (`961d21a` vs `HEAD`)

Evaluated on the **exact same 249 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 12.45% | **44.18%** | **+31.73 pp** |
| Top-5 Accuracy | 25.70% | **74.70%** | **+49.00 pp** |
| Mean Target Confidence | 0.0732 | **0.3122** | **+0.2390** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+86 / -7** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |
| `HELICOPTER` | `BALLOON` (0.001) | `HELICOPTER` (0.956) | +0.9550 |
| `CLEAN` | `STORY` (0.000) | `CLEAN` (0.936) | +0.9357 |
| `JACKET` | `CHOCOLATE` (0.006) | `JACKET` (0.934) | +0.9288 |
| `FIND` | `LOUD` (0.004) | `FIND` (0.915) | +0.9109 |
| `PAJAMAS` | `NOW` (0.004) | `PAJAMAS` (0.912) | +0.9085 |
| `TV` | `NO` (0.001) | `TV` (0.905) | +0.9042 |
| `BLACK` | `LION` (0.002) | `BLACK` (0.891) | +0.8889 |
| `NAP` | `CHEEK` (0.001) | `NAP` (0.886) | +0.8855 |
| `OLD` | `POLICE` (0.004) | `OLD` (0.888) | +0.8848 |
| `TALK` | `FINE` (0.002) | `TALK` (0.876) | +0.8744 |

## 4. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `CAN` | `mocap_mediapipe` | 0.0003 | `NIGHT` (0.834) | No |
| `DAD` | `mocap_mediapipe` | 0.0003 | `TREE` (0.402) | No |
| `HEN` | `mocap_mediapipe` | 0.0003 | `FALL` (0.832) | No |
| `LAMP` | `mocap_mediapipe` | 0.0003 | `TONGUE` (0.575) | No |
| `JEANS` | `mocap_mediapipe` | 0.0004 | `TV` (0.672) | No |
| `PENCIL` | `mocap_mediapipe` | 0.0007 | `TV` (0.641) | No |
| `WOLF` | `mocap_mediapipe` | 0.0008 | `OUTSIDE` (0.919) | No |
| `GOOSE` | `mocap_mediapipe` | 0.0009 | `NIGHT` (0.878) | No |
| `SMILE` | `mocap_mediapipe` | 0.0009 | `MOUTH` (0.641) | No |
| `CAT` | `mocap_mediapipe` | 0.0010 | `HAIR` (0.899) | Yes |
| `GLASSWINDOW` | `mocap_mediapipe` | 0.0010 | `EYE` (0.794) | No |
| `ICECREAM` | `mocap_mediapipe` | 0.0010 | `AUNT` (0.438) | No |
| `WET` | `mocap_mediapipe` | 0.0010 | `OUTSIDE` (0.509) | No |
| `SAD` | `mocap_mediapipe` | 0.0012 | `SICK` (0.362) | No |
| `PERSON` | `mocap_mediapipe` | 0.0013 | `NIGHT` (0.637) | No |
| `LIPS` | `mocap_mediapipe` | 0.0014 | `EYE` (0.801) | No |
| `SUN` | `mocap_mediapipe` | 0.0016 | `OUTSIDE` (0.810) | No |
| `NOT` | `mocap_mediapipe` | 0.0017 | `JACKET` (0.773) | No |
| `SLEEPY` | `mocap_mediapipe` | 0.0017 | `OUTSIDE` (0.367) | No |
| `TIGER` | `mocap_mediapipe` | 0.0017 | `OUTSIDE` (0.168) | No |

## 5. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `CAN` | `NIGHT` | 1 |
| `DAD` | `TREE` | 1 |
| `HEN` | `FALL` | 1 |
| `LAMP` | `TONGUE` | 1 |
| `JEANS` | `TV` | 1 |
| `PENCIL` | `TV` | 1 |
| `WOLF` | `OUTSIDE` | 1 |
| `GOOSE` | `NIGHT` | 1 |
| `SMILE` | `MOUTH` | 1 |
| `CAT` | `HAIR` | 1 |
| `GLASSWINDOW` | `EYE` | 1 |
| `ICECREAM` | `AUNT` | 1 |
| `WET` | `OUTSIDE` | 1 |
| `SAD` | `SICK` | 1 |
| `PERSON` | `NIGHT` | 1 |
