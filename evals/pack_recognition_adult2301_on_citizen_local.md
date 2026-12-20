# Language Pack Sign Recognition QC Report — `asl-citizen-local`

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-citizen-local` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos) |
| Total Clips Evaluated | 2349 |
| Overlapping Recognizer Vocab Clips | 2300 |
| Out-of-Vocab Clips | 49 |
| **Overall Top-1 Accuracy** | **21.91%** (95% Wilson CI: 20.3%–23.6%) |
| **Overall Top-5 Accuracy** | **42.52%** (95% Wilson CI: 40.5%–44.5%) |
| **Mean Target Confidence** | **0.0987** |
| Recognizer Unseen-Signer Test Top-1 | 0.00% |
| Recognizer Unseen-Signer Test Top-5 | 0.00% |
| ONNX Model Size | 14.97 MB |
| ONNX CPU Inference Latency | 5.38 ms/clip |

## 2. Breakdown by Clip Source (PopSign Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 2265 | 22.25% | 43.18% | 0.1002 |
| `procedural` | 35 | 0.00% | 0.00% | 0.0006 |

## 3. `X-17` 3-Bone Thumb-Fix Quantitative Ablation (`961d21a` vs `HEAD`)

Evaluated on the **exact same 0 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 0.00% | **0.00%** | **+0.00 pp** |
| Top-5 Accuracy | 0.00% | **0.00%** | **+0.00 pp** |
| Mean Target Confidence | 0.0000 | **0.0000** | **+0.0000** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+0 / -0** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |

## 4. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `9OCLOCK` | `mocap_mediapipe` | 0.0000 | `CHURCH` (0.731) | No |
| `AFTER` | `mocap_mediapipe` | 0.0000 | `FORFEIT` (0.495) | No |
| `ANSWER` | `procedural` | 0.0000 | `LANGUAGE` (0.505) | No |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.404) | No |
| `BASKET` | `mocap_mediapipe` | 0.0000 | `CHARACTER` (0.045) | No |
| `BATTERY` | `mocap_mediapipe` | 0.0000 | `SCARED` (0.070) | No |
| `BEND` | `mocap_mediapipe` | 0.0000 | `ENVELOPE` (0.099) | No |
| `BERRY` | `mocap_mediapipe` | 0.0000 | `BADGE` (0.114) | No |
| `CAN` | `mocap_mediapipe` | 0.0000 | `BALANCE` (0.290) | No |
| `CARDS` | `mocap_mediapipe` | 0.0000 | `BATH` (0.064) | No |
| `CARVE` | `mocap_mediapipe` | 0.0000 | `CLOCK` (0.095) | No |
| `CHANGE` | `mocap_mediapipe` | 0.0000 | `BADGE` (0.132) | No |
| `CHAT` | `mocap_mediapipe` | 0.0000 | `CERTIFICATE` (0.153) | No |
| `CLOSET` | `mocap_mediapipe` | 0.0000 | `TOY` (0.099) | No |
| `COFFEE` | `mocap_mediapipe` | 0.0000 | `BADGE` (0.058) | No |
| `COUNTRY` | `mocap_mediapipe` | 0.0000 | `FALL` (0.336) | No |
| `CREWCUT` | `mocap_mediapipe` | 0.0000 | `CLOCK` (0.194) | No |
| `DART` | `mocap_mediapipe` | 0.0000 | `RADIO` (0.187) | No |
| `DECLINE` | `mocap_mediapipe` | 0.0000 | `CHURCH` (0.208) | No |
| `DISTRACTED` | `mocap_mediapipe` | 0.0000 | `NOTHING` (0.564) | No |

## 5. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `9OCLOCK` | `CHURCH` | 1 |
| `AFTER` | `FORFEIT` | 1 |
| `ANSWER` | `LANGUAGE` | 1 |
| `ARM` | `HEARING` | 1 |
| `BASKET` | `CHARACTER` | 1 |
| `BATTERY` | `SCARED` | 1 |
| `BEND` | `ENVELOPE` | 1 |
| `BERRY` | `BADGE` | 1 |
| `CAN` | `BALANCE` | 1 |
| `CARDS` | `BATH` | 1 |
| `CARVE` | `CLOCK` | 1 |
| `CHANGE` | `BADGE` | 1 |
| `CHAT` | `CERTIFICATE` | 1 |
| `CLOSET` | `TOY` | 1 |
| `COFFEE` | `BADGE` | 1 |
