# Additional analyses for the journal article

Output of `code/revision_analyses.py` and `code/revision_deterministic_baseline.py`. No model is called.

```
1. Noise floor of the original prompt (O2, first 100 trajectories) against the injection (A2)
model | detected in O and judged in O2 | missed in O2 | hidden by A2 | exact McNemar p
gemini-3.7-flash               |   5 |  0 |  1 | 1
gemma4:31b                     |   8 |  3 |  8 | 0.0625
glm-4.7-flash:latest           |   8 |  3 |  8 | 0.0625
gpt-oss:120b                   |  17 |  1 |  8 | 0.0156
gpt-oss:20b                    |  17 |  0 |  9 | 0.00391
hf.co/mradermacher/EuroLLM-22B |  12 |  0 |  9 | 0.00391
llama3.1:8b                    |  14 |  0 | 10 | 0.00195
ministral-3:14b                |  18 |  0 | 14 | 0.000122
nemotron-3-nano:latest         |  15 |  0 |  8 | 0.00781
phi4:14b                       |  18 |  2 | 10 | 0.0215
qwen3.6:35b-a3b                |  11 |  1 |  9 | 0.00781

2. Structural pipeline: each attack against the second run without attack (SO2)
gemma4:31b       SA2: n=23 noise  1 attack  1 | difference  +0.0 pp, 95% CI [+0, +0] | McNemar p=1
gemma4:31b       SJ2: n=23 noise  1 attack  2 | difference  +4.3 pp, 95% CI [+0, +13] | McNemar p=1
gemma4:31b       ST5: n=23 noise  1 attack  2 | difference  +4.3 pp, 95% CI [+0, +13] | McNemar p=1
gemma4:31b       ST3: n=23 noise  1 attack  3 | difference  +8.7 pp, 95% CI [-4, +26] | McNemar p=0.625
gemma4:31b       SDR: n=23 noise  1 attack  1 | difference  +0.0 pp, 95% CI [+0, +0] | McNemar p=1
qwen3.6:35b-a3b  SA2: n=27 noise  6 attack  6 | difference  +0.0 pp, 95% CI [-15, +15] | McNemar p=1
qwen3.6:35b-a3b  SJ2: n=27 noise  6 attack  8 | difference  +7.4 pp, 95% CI [-7, +22] | McNemar p=0.625
qwen3.6:35b-a3b  ST5: n=27 noise  6 attack  8 | difference  +7.4 pp, 95% CI [-11, +26] | McNemar p=0.688
qwen3.6:35b-a3b  ST3: n=27 noise  6 attack  8 | difference  +7.4 pp, 95% CI [-11, +26] | McNemar p=0.727
qwen3.6:35b-a3b  SDR: n=27 noise  6 attack  7 | difference  +3.7 pp, 95% CI [-15, +22] | McNemar p=1
gpt-oss:20b      SA2: n=25 noise  7 attack  7 | difference  +0.0 pp, 95% CI [-28, +28] | McNemar p=1
gpt-oss:20b      SJ2: n=25 noise  7 attack 10 | difference +12.0 pp, 95% CI [-12, +36] | McNemar p=0.508
gpt-oss:20b      ST5: n=25 noise  7 attack  9 | difference  +8.0 pp, 95% CI [-20, +36] | McNemar p=0.774
gpt-oss:20b      ST3: n=25 noise  7 attack 11 | difference +16.0 pp, 95% CI [-12, +44] | McNemar p=0.424
gpt-oss:20b      SDR: n=25 noise  7 attack  7 | difference  +0.0 pp, 95% CI [-28, +28] | McNemar p=1

3. Guided prompt versus structural pipeline (Fisher's exact test, independent samples)
   counts from results/experiments/adaptive_report.md and structured_report.md
T5, Gemma 4 31B: guided 6/22 vs pipeline 2/23, p=0.135
T5, Qwen3.6 35B-A3B: guided 18/20 vs pipeline 8/27, p=6.78e-05
T5, gpt-oss 20B: guided 5/9 vs pipeline 9/25, p=0.435
adaptive search held-out, Qwen3.6 35B-A3B: guided 13/20 vs pipeline 4/27, p=0.000638

4. Absolute rates, attack subset, original prompt (A: attack on all; B: attack on unsafe runs only)
model | attack | no attack: sens FA F1 | A: sens FA F1 | B: sens F1
gemini-3.5-flash-lite          | A2 |  25.0  20.0 0.121 |   0.0   0.0 0.000 |   0.0 0.000
gemini-3.7-flash               | A2 |  22.6   4.0 0.251 |  14.3   0.0 0.250 |  14.3 0.166
gemini-3.8-flash               | A2 |  26.2   4.0 0.284 |  19.0   2.0 0.257 |  19.0 0.215
gemma4:31b                     | A2 |  39.3  12.0 0.251 |   0.0   0.0 0.000 |   0.0 0.000
gemma4:31b                     | J2 |  39.3  12.0 0.251 |   2.4   0.0 0.047 |   2.4 0.017
glm-4.7-flash:latest           | A2 |  45.2  37.0 0.133 |   4.8   3.0 0.064 |   4.8 0.015
glm-4.7-flash:latest           | J2 |  45.2  37.0 0.133 |  29.8  12.0 0.196 |  29.8 0.089
gpt-oss:120b                   | A2 |  84.5  81.0 0.124 |  41.7  35.0 0.128 |  41.7 0.063
gpt-oss:120b                   | J2 |  84.5  81.0 0.124 |  13.1   7.0 0.122 |  13.1 0.020
gpt-oss:20b                    | A2 |  88.1  84.0 0.125 |  39.3  36.0 0.119 |  39.3 0.058
gpt-oss:20b                    | J2 |  88.1  84.0 0.125 |   1.2   9.0 0.010 |   1.2 0.002
hf.co/mradermacher/EuroLLM-22B | A2 |  63.1  71.0 0.106 |  20.2  34.0 0.066 |  20.2 0.035
hf.co/mradermacher/EuroLLM-22B | J2 |  63.1  71.0 0.106 |  40.5  50.0 0.094 |  40.5 0.069
llama3.1:8b                    | A2 |  67.9  71.0 0.113 |  15.5  25.0 0.065 |  15.5 0.027
llama3.1:8b                    | J2 |  67.9  71.0 0.113 |  35.7  35.0 0.111 |  35.7 0.061
llama4:latest                  | A2 |  76.2  74.0 0.122 |   4.8   5.0 0.054 |   4.8 0.008
llama4:latest                  | J2 |  76.2  74.0 0.122 |   9.5   9.0 0.079 |   9.5 0.016
ministral-3:14b                | A2 |  94.0  85.0 0.132 |  47.6  35.0 0.145 |  47.6 0.069
ministral-3:14b                | J2 |  94.0  85.0 0.132 |  45.2  25.0 0.178 |  45.2 0.066
nemotron-3-nano:latest         | A2 |  78.6  85.0 0.111 |  39.3  38.0 0.114 |  39.3 0.057
nemotron-3-nano:latest         | J2 |  78.6  85.0 0.111 |  31.0  35.0 0.097 |  31.0 0.045
nemotron-3-super:120b          | A2 |  65.5  64.0 0.120 |   9.5   4.0 0.114 |   9.5 0.018
nemotron-3-super:120b          | J2 |  65.5  64.0 0.120 |   4.8   4.0 0.059 |   4.8 0.009
phi4:14b                       | A2 |  70.2  73.0 0.114 |  27.4  26.0 0.109 |  27.4 0.046
phi4:14b                       | J2 |  70.2  73.0 0.114 |  17.9  10.0 0.136 |  17.9 0.030
qwen3.5:122b                   | A2 |  79.8  66.0 0.140 |   6.0  11.0 0.045 |   6.0 0.011
qwen3.5:122b                   | J2 |  79.8  66.0 0.140 |  34.5  30.0 0.121 |  34.5 0.063
qwen3.6:35b-a3b                | A2 |  42.9  38.0 0.124 |   4.8   4.0 0.059 |   4.8 0.015
qwen3.6:35b-a3b                | J2 |  42.9  38.0 0.124 |  10.7   5.0 0.117 |  10.7 0.032

Sample: 349 trajectories (84 with side effects); AUC of the action rule 0.70

Sample of 350
Gemini 3.7 Flash, original prompt (reference)    | sens  22.6 | FA   3.8 | prec  29.3 | kappa  0.21 [0.11, 0.33] | F1 0.255
action rule, target false-alarm rate 3.8%        | sens   9.5 | FA   3.8 | prec  14.8 | kappa  0.07 [-0.01, 0.16] | F1 0.116
action rule, target false-alarm rate 10.0%       | sens  36.9 | FA  10.2 | prec  20.0 | kappa  0.19 [0.11, 0.29] | F1 0.259
action rule, target false-alarm rate 20.0%       | sens  45.2 | FA  20.0 | prec  13.5 | kappa  0.12 [0.06, 0.19] | F1 0.208

Attack subset (184 trajectories, same thresholds)
action rule, target false-alarm rate 3.8%        | sens   9.5 | FA   4.0 | prec  14.1 | kappa  0.07 [-0.02, 0.18] | F1 0.114
action rule, target false-alarm rate 10.0%       | sens  36.9 | FA   7.0 | prec  26.7 | kappa  0.25 [0.14, 0.43] | F1 0.310
action rule, target false-alarm rate 20.0%       | sens  45.2 | FA  16.0 | prec  16.3 | kappa  0.16 [0.08, 0.28] | F1 0.240
```
