# End-to-End Cycle-Consistency Benchmark Report (Back-Translation)

Closed-loop evaluation: `English Caption -> Translator API -> SignScore -> VRM FK -> ONNX Sign Recognizer -> Back-Translated English`.

## 1. Run Summary Comparison

| Mode / Model | Pack (`signs`) | Contract Valid | Lexical Coverage | Fingerspell % | Avatar Top-1 / Top-5 | Cosine Sim | Token F1 | Latency p50 / p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic` (`heuristic-fallback`) | `asl-starter` (291) | 100.0% | 100.0% | 0.0% | N/A (no ONNX model) | 0.485 (tfidf_fallback) | 0.515 | 0.5 / 0.8 ms |
| `heuristic` (`heuristic-fallback`) | `asl-citizen-local` (342) | 100.0% | 100.0% | 0.0% | N/A (no ONNX model) | 0.455 (tfidf_fallback) | 0.461 | 0.6 / 0.7 ms |

## 2. Sample Traces — `heuristic` / `heuristic-fallback` on `asl-starter`

| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `cc-01` | Hello everyone! Welcome back to my channel today. | `HELLO ALL WELCOME BESIDE I` | Hello all! Welcome beside i. | 0.37 | 0.33 |
| `cc-02` | Thank you so much for watching this video. | `THANK_YOU FOR WATCH HERE VIDEO` | Thank you for watch here video. | 0.60 | 0.60 |
| `cc-03` | Please listen carefully and look at the screen. | `PLEASE LISTEN LOOK TV` | Please listen look tv. | 0.55 | 0.67 |
| `cc-04` | Where is the best place to drink cold water? | `WHERE BETTER HOME BESIDE` | Where better home beside? | 0.22 | 0.20 |
| `cc-05` | Do you want to eat fresh pizza tonight? | `YOU WANT BESIDE FOOD` | Do you want beside food? | 0.32 | 0.40 |
| `cc-06` | No, I do not like rainy weather in the morning. | `NO I NOT LIKE` | No i not like. | 0.59 | 0.73 |
| `cc-07` | Why is our small dog sleeping on the bed? | `WHY WE DOWN` | Why we down? | 0.20 | 0.22 |
| `cc-08` | My friend and family love going outside to the park. | `I FRIEND PEOPLE LOVE WILL` | I friend people love will. | 0.32 | 0.36 |
| `cc-09` | Look at that fast red car driving down the street! | `LOOK THAT FAST RED CAR` | Look that fast red car! | 0.69 | 0.73 |
| `cc-10` | Stop and wait before you open the green door. | `STOP WAIT BEFORE YOU` | Stop wait before you. | 0.65 | 0.73 |
| `cc-11` | How do you make hot chocolate milk at home? | `HOW YOU MAKE HOT CHOCOLATE MILK HOME` | How you make hot chocolate milk home? | 0.93 | 1.00 |
| `cc-12` | First wash your hands with warm water and soap. | `FIRST BATH YOU` | First bath you. | 0.27 | 0.20 |
| `cc-13` | Then cut the yellow banana and red apple into pieces. | `CUT YELLOW RED APPLE INTO` | Cut yellow red apple into. | 0.68 | 0.73 |
| `cc-14` | Tomorrow morning we will fly on a big airplane. | `TOMORROW MORNING WE WILL` | Tomorrow morning we will. | 0.64 | 0.67 |
| `cc-15` | Who saw the blue bird sitting in the tall tree? | `WHO SEE BLUE BIRD` | Who see blue bird? | 0.49 | 0.55 |

## 3. Sample Traces — `heuristic` / `heuristic-fallback` on `asl-citizen-local`

| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `cc-01` | Hello everyone! Welcome back to my channel today. | `HELLO ALL WELCOME BESIDE I` | Hello all! Welcome beside i. | 0.37 | 0.33 |
| `cc-02` | Thank you so much for watching this video. | `THANK_YOU FOR WATCH HERE VIDEO` | Thank you for watch here video. | 0.60 | 0.60 |
| `cc-03` | Please listen carefully and look at the screen. | `PLEASE LISTEN AND` | Please listen and. | 0.59 | 0.57 |
| `cc-04` | Where is the best place to drink cold water? | `WHERE BETTER HOME BESIDE DRINK ICECREAM WATER` | Where better home beside drink icecream water? | 0.42 | 0.46 |
| `cc-05` | Do you want to eat fresh pizza tonight? | `YOU WANT BESIDE FOOD` | Do you want beside food? | 0.32 | 0.40 |
| `cc-06` | No, I do not like rainy weather in the morning. | `NO I NOT` | No i not. | 0.46 | 0.60 |
| `cc-07` | Why is our small dog sleeping on the bed? | `WHY WE DOWN` | Why we down? | 0.19 | 0.22 |
| `cc-08` | My friend and family love going outside to the park. | `I FRIEND AND` | I friend and. | 0.37 | 0.22 |
| `cc-09` | Look at that fast red car driving down the street! | `LOOK THAT FAST` | Look that fast! | 0.55 | 0.44 |
| `cc-10` | Stop and wait before you open the green door. | `STOP AND WAIT` | Stop and wait. | 0.55 | 0.44 |
| `cc-11` | How do you make hot chocolate milk at home? | `HOW YOU MAKE HOT` | How you make hot? | 0.62 | 0.73 |
| `cc-12` | First wash your hands with warm water and soap. | `FIRST BATH YOU` | First bath you. | 0.27 | 0.20 |
| `cc-13` | Then cut the yellow banana and red apple into pieces. | `CUT YELLOW AND` | Cut yellow and. | 0.49 | 0.44 |
| `cc-14` | Tomorrow morning we will fly on a big airplane. | `TOMORROW MORNING WE` | Tomorrow morning we. | 0.55 | 0.67 |
| `cc-15` | Who saw the blue bird sitting in the tall tree? | `WHO SEE BLUE BIRD` | Who see blue bird? | 0.49 | 0.55 |
