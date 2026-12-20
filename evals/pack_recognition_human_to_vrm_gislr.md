# Language Pack Sign Recognition QC Report — `asl-starter`

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-starter` |
| Total Clips Evaluated | 291 |
| Overlapping Recognizer Vocab Clips | 249 |
| Out-of-Vocab Clips | 42 |
| **Overall Top-1 Accuracy** | **37.75%** (95% Wilson CI: 32.0%–43.9%) |
| **Overall Top-5 Accuracy** | **62.65%** (95% Wilson CI: 56.5%–68.4%) |
| **Mean Target Confidence** | **0.2449** |
| Recognizer Unseen-Signer Test Top-1 | 61.43% |
| Recognizer Unseen-Signer Test Top-5 | 84.12% |
| ONNX Model Size | 12.96 MB |
| ONNX CPU Inference Latency | 5.32 ms/clip |

## 2. Breakdown by Clip Source (PopSign Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 249 | 37.75% | 62.65% | 0.2449 |
| `procedural` | 0 | 0.00% | 0.00% | 0.0000 |

## 3. `X-17` 3-Bone Thumb-Fix Quantitative Ablation (`961d21a` vs `HEAD`)

Evaluated on the **exact same 249 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 7.23% | **37.75%** | **+30.52 pp** |
| Top-5 Accuracy | 19.28% | **62.65%** | **+43.37 pp** |
| Mean Target Confidence | 0.0487 | **0.2449** | **+0.1962** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+81 / -5** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |
| `HELICOPTER` | `FINE` (0.001) | `HELICOPTER` (0.931) | +0.9303 |
| `WEUS` | `RADIO` (0.008) | `WEUS` (0.929) | +0.9205 |
| `TASTE` | `FINGER` (0.012) | `TASTE` (0.933) | +0.9204 |
| `POTTY` | `CHOCOLATE` (0.002) | `POTTY` (0.899) | +0.8976 |
| `TV` | `NO` (0.001) | `TV` (0.897) | +0.8969 |
| `FROG` | `PUZZLE` (0.005) | `FROG` (0.900) | +0.8953 |
| `PAJAMAS` | `NOW` (0.002) | `PAJAMAS` (0.881) | +0.8789 |
| `BLACK` | `LION` (0.001) | `BLACK` (0.876) | +0.8752 |
| `JACKET` | `CHOCOLATE` (0.013) | `JACKET` (0.874) | +0.8614 |
| `PIG` | `POLICE` (0.007) | `PIG` (0.861) | +0.8539 |

## 4. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `JEANS` | `mocap_mediapipe` | 0.0002 | `POTTY` (0.485) | No |
| `CAN` | `mocap_mediapipe` | 0.0003 | `NIGHT` (0.834) | No |
| `GIRL` | `mocap_mediapipe` | 0.0003 | `JACKET` (0.523) | No |
| `SAD` | `mocap_mediapipe` | 0.0003 | `WHY` (0.789) | No |
| `ICECREAM` | `mocap_mediapipe` | 0.0004 | `AUNT` (0.508) | No |
| `PENCIL` | `mocap_mediapipe` | 0.0005 | `TV` (0.471) | No |
| `BUG` | `mocap_mediapipe` | 0.0006 | `HELICOPTER` (0.835) | No |
| `DAD` | `mocap_mediapipe` | 0.0006 | `NOISY` (0.471) | No |
| `GOOSE` | `mocap_mediapipe` | 0.0006 | `NIGHT` (0.685) | No |
| `SMILE` | `mocap_mediapipe` | 0.0007 | `MOUTH` (0.303) | No |
| `CLOSET` | `mocap_mediapipe` | 0.0008 | `PUPPY` (0.071) | No |
| `GRANDMA` | `mocap_mediapipe` | 0.0008 | `BYE` (0.244) | No |
| `HAT` | `mocap_mediapipe` | 0.0008 | `HELICOPTER` (0.479) | No |
| `LAMP` | `mocap_mediapipe` | 0.0008 | `WEUS` (0.080) | No |
| `SUN` | `mocap_mediapipe` | 0.0008 | `WOLF` (0.356) | No |
| `YOURSELF` | `mocap_mediapipe` | 0.0008 | `HAVE` (0.589) | No |
| `FARM` | `mocap_mediapipe` | 0.0009 | `SHIRT` (0.267) | No |
| `HEN` | `mocap_mediapipe` | 0.0010 | `FALL` (0.616) | No |
| `NOW` | `mocap_mediapipe` | 0.0010 | `DRAWER` (0.813) | No |
| `PERSON` | `mocap_mediapipe` | 0.0012 | `NIGHT` (0.537) | No |

## 5. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `JEANS` | `POTTY` | 1 |
| `CAN` | `NIGHT` | 1 |
| `GIRL` | `JACKET` | 1 |
| `SAD` | `WHY` | 1 |
| `ICECREAM` | `AUNT` | 1 |
| `PENCIL` | `TV` | 1 |
| `BUG` | `HELICOPTER` | 1 |
| `DAD` | `NOISY` | 1 |
| `GOOSE` | `NIGHT` | 1 |
| `SMILE` | `MOUTH` | 1 |
| `CLOSET` | `PUPPY` | 1 |
| `GRANDMA` | `BYE` | 1 |
| `HAT` | `HELICOPTER` | 1 |
| `LAMP` | `WEUS` | 1 |
| `SUN` | `WOLF` | 1 |
