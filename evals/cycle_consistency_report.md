# End-to-End Cycle-Consistency Benchmark Report (Back-Translation)

Closed-loop evaluation: `English Caption -> Translator API -> SignScore -> VRM FK -> ONNX Sign Recognizer -> Back-Translated English`.

> **Model attribution note:** The earlier cycle-consistency avatar Top-1 scores of **89.6% / 92.5%** (`asl-starter`) and **91.5% / 96.6%** (`asl-citizen-local`) reported in commit `446577a` were produced by **`sign_recognizer_vrm.onnx`** (the legacy v1 **circular** 250-class GISLR model trained on VRM-retargeted direct FK joints, not raw human videos). The post-`X-26` runs below were executed without an ONNX recognizer loaded (`N/A`); for non-circular avatar intelligibility, see the rendered `--view webcam` video evaluations with the human-trained models (`sign_recognizer_human_asl_citizen_2301.onnx` and `sign_recognizer_human_gislr.onnx`).

## 1. Run Summary Comparison

| Mode / Model | Pack (`signs`) | Contract Valid | Lexical Coverage | Fingerspell % | Avatar Top-1 / Top-5 | Cosine Sim | Token F1 | Latency p50 / p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic` (`heuristic-fallback`) | `asl-starter` (291) | 100.0% | 100.0% | 0.0% | N/A (no ONNX model) | 0.507 (tfidf_fallback) | 0.554 | 0.5 / 0.6 ms |
| `heuristic` (`heuristic-fallback`) | `asl-citizen-local` (2349) | 100.0% | 100.0% | 0.0% | N/A (no ONNX model) | 0.609 (tfidf_fallback) | 0.671 | 2.0 / 2.4 ms |

## 2. Sample Traces — `heuristic` / `heuristic-fallback` on `asl-starter`

| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `cc-01` | Hello everyone! Welcome back to my channel today. | `HELLO ALL WELCOME I TV` | Hello all! Welcome i tv. | 0.37 | 0.33 |
| `cc-02` | Thank you so much for watching this video. | `THANK_YOU FOR WATCH VIDEO` | Thank you for watch video. | 0.65 | 0.67 |
| `cc-03` | Please listen carefully and look at the screen. | `PLEASE LISTEN LOOK TV` | Please listen look tv. | 0.56 | 0.67 |
| `cc-04` | Where is the best place to drink cold water? | `WHERE BETTER DRINK ICECREAM` | Where better drink icecream? | 0.37 | 0.40 |
| `cc-05` | Do you want to eat fresh pizza tonight? | `YOU WANT FOOD CLEAN` | Do you want food clean? | 0.30 | 0.40 |
| `cc-06` | No, I do not like rainy weather in the morning. | `NO I NOT LIKE RAIN` | No i not like rain. | 0.58 | 0.67 |
| `cc-07` | Why is our small dog sleeping on the bed? | `WHY WE DOG` | Why we dog? | 0.40 | 0.44 |
| `cc-08` | My friend and family love going outside to the park. | `I FRIEND LOVE OUTSIDE GRASS` | I friend love outside grass. | 0.50 | 0.50 |
| `cc-09` | Look at that fast red car driving down the street! | `LOOK FAST RED CAR` | Look fast red car! | 0.60 | 0.73 |
| `cc-10` | Stop and wait before you open the green door. | `STOP WAIT BEFORE YOU OPEN` | Stop wait before you open. | 0.77 | 0.83 |
| `cc-11` | How do you make hot chocolate milk at home? | `HOW YOU MAKE HOT CHOCOLATE MILK` | How you make hot chocolate milk? | 0.85 | 0.92 |
| `cc-12` | First wash your hands with warm water and soap. | `FIRST BATH YOU` | First bath you. | 0.27 | 0.20 |
| `cc-13` | Then cut the yellow banana and red apple into pieces. | `CUT YELLOW RED APPLE INTO` | Cut yellow red apple into. | 0.69 | 0.73 |
| `cc-14` | Tomorrow morning we will fly on a big airplane. | `TOMORROW MORNING WE WILL` | Tomorrow morning we will. | 0.64 | 0.67 |
| `cc-15` | Who saw the blue bird sitting in the tall tree? | `WHO SEE BLUE BIRD` | Who see blue bird? | 0.48 | 0.55 |

## 3. Sample Traces — `heuristic` / `heuristic-fallback` on `asl-citizen-local`

| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `cc-01` | Hello everyone! Welcome back to my channel today. | `HELLO ALL WELCOME MY` | Hello all! Welcome my. | 0.48 | 0.55 |
| `cc-02` | Thank you so much for watching this video. | `THANK_YOU MUCH FOR WATCH VIDEO` | Thank you much for watch video. | 0.75 | 0.80 |
| `cc-03` | Please listen carefully and look at the screen. | `PLEASE LISTEN LOOK AT TV` | Please listen look at tv. | 0.61 | 0.67 |
| `cc-04` | Where is the best place to drink cold water? | `WHERE BEST PLACE` | Where best place? | 0.64 | 0.67 |
| `cc-05` | Do you want to eat fresh pizza tonight? | `YOU WANT EAT CLEAN PIZZA` | Do you want eat clean pizza? | 0.64 | 0.73 |
| `cc-06` | No, I do not like rainy weather in the morning. | `NO I NOT LIKE RAIN` | No i not like rain. | 0.60 | 0.67 |
| `cc-07` | Why is our small dog sleeping on the bed? | `WHY OUR SMALL` | Why our small? | 0.57 | 0.67 |
| `cc-08` | My friend and family love going outside to the park. | `MY FRIEND FAMILY LOVE` | My friend family love. | 0.66 | 0.73 |
| `cc-09` | Look at that fast red car driving down the street! | `LOOK FAST RED CAR` | Look fast red car! | 0.60 | 0.73 |
| `cc-10` | Stop and wait before you open the green door. | `STOP WAIT BEFORE YOU OPEN` | Stop wait before you open. | 0.77 | 0.83 |
| `cc-11` | How do you make hot chocolate milk at home? | `HOW YOU MAKE HOT CHOCOLATE MILK` | How you make hot chocolate milk? | 0.86 | 0.92 |
| `cc-12` | First wash your hands with warm water and soap. | `FIRST WASH YOUR` | First wash your. | 0.56 | 0.60 |
| `cc-13` | Then cut the yellow banana and red apple into pieces. | `CUT YELLOW BANANA RED` | Cut yellow banana red. | 0.66 | 0.73 |
| `cc-14` | Tomorrow morning we will fly on a big airplane. | `TOMORROW MORNING WE WILL` | Tomorrow morning we will. | 0.64 | 0.67 |
| `cc-15` | Who saw the blue bird sitting in the tall tree? | `WHO SAW BLUE` | Who saw blue? | 0.53 | 0.60 |
