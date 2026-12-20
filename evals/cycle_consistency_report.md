# End-to-End Cycle-Consistency Benchmark Report (Back-Translation)

Closed-loop evaluation: `English Caption -> Translator API -> SignScore -> VRM FK -> ONNX Sign Recognizer -> Back-Translated English`.

## 1. Run Summary Comparison

| Mode / Model | Pack (`signs`) | Contract Valid | Lexical Coverage | Fingerspell % | Avatar Top-1 / Top-5 | Cosine Sim | Token F1 | Latency p50 / p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic` (`heuristic-fallback`) | `asl-starter` (291) | 100.0% | 100.0% | 0.0% | 89.6% / 92.5% | 0.464 (tfidf_fallback) | 0.489 | 0.7 / 0.9 ms |
| `heuristic` (`heuristic-fallback`) | `asl-citizen-local` (2349) | 100.0% | 100.0% | 0.0% | 91.5% / 96.6% | 0.547 (tfidf_fallback) | 0.557 | 2.3 / 2.7 ms |

## 2. Sample Traces — `heuristic` / `heuristic-fallback` on `asl-starter`

| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `cc-01` | Hello everyone! Welcome back to my channel today. | `HELLO ALL WELCOME BAD I` | Hello all! Welcome bad i. | 0.39 | 0.33 |
| `cc-02` | Thank you so much for watching this video. | `THANK_YOU FOR WATCH HERE VIDEO` | Thank you for watch here video. | 0.60 | 0.60 |
| `cc-03` | Please listen carefully and look at the screen. | `PLEASE LISTEN STAIRS TV` | Please listen stairs tv. | 0.38 | 0.44 |
| `cc-04` | Where is the best place to drink cold water? | `WHERE BETTER HOME BAD` | Where better home bad? | 0.21 | 0.20 |
| `cc-05` | Do you want to eat fresh pizza tonight? | `YOU WANT BAD FOOD` | Do you want bad food? | 0.33 | 0.40 |
| `cc-06` | No, I do not like rainy weather in the morning. | `NO I NOT LIKE` | No i not like. | 0.59 | 0.73 |
| `cc-07` | Why is our small dog sleeping on the bed? | `WHY WE DOWN` | Why we down? | 0.19 | 0.22 |
| `cc-08` | My friend and family love going outside to the park. | `I FRIEND PEOPLE LOVE WILL` | I friend people love will. | 0.32 | 0.36 |
| `cc-09` | Look at that fast red car driving down the street! | `STAIRS THAT FAST RED CAR` | Stairs that fast red car! | 0.52 | 0.55 |
| `cc-10` | Stop and wait before you open the green door. | `STOP WAIT BEFORE YOU` | Stop wait before you. | 0.65 | 0.73 |
| `cc-11` | How do you make hot chocolate milk at home? | `HOW YOU MAKE HOT CHOCOLATE MILK HOME` | How you make hot chocolate milk home? | 0.93 | 1.00 |
| `cc-12` | First wash your hands with warm water and soap. | `FIRST BATH YOU` | First bath you. | 0.27 | 0.20 |
| `cc-13` | Then cut the yellow banana and red apple into pieces. | `CUT YELLOW RED APPLE INTO` | Cut yellow red apple into. | 0.69 | 0.73 |
| `cc-14` | Tomorrow morning we will fly on a big airplane. | `TOMORROW MORNING WE WILL` | Tomorrow morning we will. | 0.64 | 0.67 |
| `cc-15` | Who saw the blue bird sitting in the tall tree? | `WHO SEE BLUE BIRD` | Who see blue bird? | 0.49 | 0.55 |

## 3. Sample Traces — `heuristic` / `heuristic-fallback` on `asl-citizen-local`

| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `cc-01` | Hello everyone! Welcome back to my channel today. | `HELLO WELCOME TO` | Hello! Welcome to. | 0.55 | 0.44 |
| `cc-02` | Thank you so much for watching this video. | `THANK_YOU SO MUCH` | Thank you so much. | 0.64 | 0.75 |
| `cc-03` | Please listen carefully and look at the screen. | `PLEASE LISTEN AND STAIRS` | Please listen and stairs. | 0.48 | 0.50 |
| `cc-04` | Where is the best place to drink cold water? | `WHERE BEST PLACE` | Where best place? | 0.64 | 0.67 |
| `cc-05` | Do you want to eat fresh pizza tonight? | `YOU WANT TO` | Do you want to? | 0.53 | 0.50 |
| `cc-06` | No, I do not like rainy weather in the morning. | `NO I NOT` | No i not. | 0.48 | 0.60 |
| `cc-07` | Why is our small dog sleeping on the bed? | `WHY OUR SMALL` | Why our small? | 0.57 | 0.67 |
| `cc-08` | My friend and family love going outside to the park. | `MY FRIEND AND` | My friend and. | 0.47 | 0.44 |
| `cc-09` | Look at that fast red car driving down the street! | `STAIRS AT THAT FAST` | Stairs at that fast! | 0.43 | 0.22 |
| `cc-10` | Stop and wait before you open the green door. | `STOP AND WAIT` | Stop and wait. | 0.55 | 0.44 |
| `cc-11` | How do you make hot chocolate milk at home? | `HOW YOU MAKE HOT CHOCOLATE MILK` | How you make hot chocolate milk? | 0.87 | 0.92 |
| `cc-12` | First wash your hands with warm water and soap. | `FIRST WASH YOUR` | First wash your. | 0.57 | 0.60 |
| `cc-13` | Then cut the yellow banana and red apple into pieces. | `THEN CUT YELLOW` | Then cut yellow. | 0.54 | 0.60 |
| `cc-14` | Tomorrow morning we will fly on a big airplane. | `TOMORROW MORNING WE WILL` | Tomorrow morning we will. | 0.66 | 0.67 |
| `cc-15` | Who saw the blue bird sitting in the tall tree? | `WHO SAW BLUE` | Who saw blue? | 0.53 | 0.60 |
