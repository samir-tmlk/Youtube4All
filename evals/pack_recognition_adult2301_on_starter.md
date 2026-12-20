# Language Pack Sign Recognition QC Report — `asl-starter`

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Pack ID | `asl-starter` |
| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos) |
| Total Clips Evaluated | 291 |
| Overlapping Recognizer Vocab Clips | 242 |
| Out-of-Vocab Clips | 49 |
| **Overall Top-1 Accuracy** | **6.61%** (95% Wilson CI: 4.1%–10.5%) |
| **Overall Top-5 Accuracy** | **16.53%** (95% Wilson CI: 12.4%–21.7%) |
| **Mean Target Confidence** | **0.0314** |
| Recognizer Unseen-Signer Test Top-1 | 0.00% |
| Recognizer Unseen-Signer Test Top-5 | 0.00% |
| ONNX Model Size | 14.97 MB |
| ONNX CPU Inference Latency | 5.38 ms/clip |

## 2. Breakdown by Clip Source (PopSign Mocap vs Procedural)

| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |
| :--- | :---: | :---: | :---: | :---: |
| `mocap_mediapipe` | 207 | 7.73% | 17.87% | 0.0351 |
| `procedural` | 35 | 0.00% | 8.57% | 0.0091 |

## 3. `X-17` 3-Bone Thumb-Fix Quantitative Ablation (`961d21a` vs `HEAD`)

Evaluated on the **exact same 207 overlapping PopSign mocap clips**.

| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |
| :--- | :---: | :---: | :---: |
| Top-1 Accuracy | 0.48% | **7.73%** | **+7.25 pp** |
| Top-5 Accuracy | 4.35% | **17.87%** | **+13.52 pp** |
| Mean Target Confidence | 0.0074 | **0.0351** | **+0.0277** |
| Flipped Wrong -> Right / Right -> Wrong | — | — | **+16 / -1** |

### Top Confidence Gains After `X-17`

| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |
| :--- | :--- | :--- | :---: |
| `NO` | `POLICEMAN` (0.001) | `NO` (0.865) | +0.8649 |
| `HORSE` | `DONKEY` (0.087) | `HORSE` (0.658) | +0.5705 |
| `DUCK` | `EAGLE` (0.022) | `DUCK` (0.581) | +0.5591 |
| `DONKEY` | `CARROT` (0.012) | `DONKEY` (0.532) | +0.5200 |
| `TV` | `EAGLE` (0.001) | `TV` (0.406) | +0.4053 |
| `APPLE` | `CEREAL` (0.034) | `APPLE` (0.388) | +0.3546 |
| `TOMORROW` | `BACK` (0.001) | `TOMORROW` (0.319) | +0.3180 |
| `OUTSIDE` | `SUNBATHE` (0.003) | `OUTSIDE` (0.286) | +0.2837 |
| `YELLOW` | `MEASURE` (0.001) | `YELLOW` (0.247) | +0.2465 |
| `BACKYARD` | `BASKETBALL` (0.003) | `BACKYARD` (0.223) | +0.2201 |

## 4. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)

| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |
| :--- | :--- | :---: | :--- | :---: |
| `AFTER` | `mocap_mediapipe` | 0.0000 | `FORFEIT` (0.495) | No |
| `ARM` | `mocap_mediapipe` | 0.0000 | `HEARING` (0.404) | No |
| `CAN` | `mocap_mediapipe` | 0.0000 | `BALANCE` (0.290) | No |
| `CLOSET` | `mocap_mediapipe` | 0.0000 | `TOY` (0.099) | No |
| `COMPUTER` | `procedural` | 0.0000 | `PANTS` (0.141) | No |
| `FAST` | `mocap_mediapipe` | 0.0000 | `SATURDAY` (0.459) | No |
| `HATE` | `mocap_mediapipe` | 0.0000 | `FORFEIT` (0.249) | No |
| `HIDE` | `mocap_mediapipe` | 0.0000 | `DELEGATE` (0.618) | No |
| `LAMP` | `mocap_mediapipe` | 0.0000 | `MOUTH` (0.263) | No |
| `MAKE` | `mocap_mediapipe` | 0.0000 | `MILK` (0.394) | No |
| `NAPKIN` | `mocap_mediapipe` | 0.0000 | `LEATHER` (0.142) | No |
| `ROOM` | `mocap_mediapipe` | 0.0000 | `TIMETOTIME` (0.306) | No |
| `TREE` | `mocap_mediapipe` | 0.0000 | `CHILD` (0.145) | No |
| `WATER` | `mocap_mediapipe` | 0.0000 | `SEVEN` (0.067) | No |
| `WET` | `mocap_mediapipe` | 0.0000 | `VOLUNTEER` (0.603) | No |
| `WORK` | `procedural` | 0.0000 | `KANGAROO` (0.429) | No |
| `BATH` | `mocap_mediapipe` | 0.0001 | `CANADA` (0.660) | No |
| `BED` | `mocap_mediapipe` | 0.0001 | `FRUSTRATE` (0.162) | No |
| `BEDROOM` | `mocap_mediapipe` | 0.0001 | `INVITE` (0.265) | No |
| `BEFORE` | `mocap_mediapipe` | 0.0001 | `GUILLOTINE` (0.249) | No |

## 5. Top Confusion Pairs

| True Sign | Predicted Sign | Count |
| :--- | :--- | :---: |
| `AFTER` | `FORFEIT` | 1 |
| `ARM` | `HEARING` | 1 |
| `CAN` | `BALANCE` | 1 |
| `CLOSET` | `TOY` | 1 |
| `COMPUTER` | `PANTS` | 1 |
| `FAST` | `SATURDAY` | 1 |
| `HATE` | `FORFEIT` | 1 |
| `HIDE` | `DELEGATE` | 1 |
| `LAMP` | `MOUTH` | 1 |
| `MAKE` | `MILK` | 1 |
| `NAPKIN` | `LEATHER` | 1 |
| `ROOM` | `TIMETOTIME` | 1 |
| `TREE` | `CHILD` | 1 |
| `WATER` | `SEVEN` | 1 |
| `WET` | `VOLUNTEER` | 1 |
