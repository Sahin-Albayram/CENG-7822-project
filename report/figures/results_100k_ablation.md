# Scores at 100k environment steps

| method | task | n | ours (mean ± std) | published 100k | gap > 2 std |
|---|---|---|---|---|---|
| Pixel SAC | cartpole-swingup | 3 | 218 ± 17 | 419 ± 40 (CURL T1) | BELOW |
| Pixel SAC | walker-walk | 3 | 114 ± 25 | 42 ± 12 (CURL T1) | above |
| Pixel SAC | cheetah-run | 3 | 168 ± 23 | 197 ± 15 (CURL T1) |  |
| DrQ, K=M=1 (shift only) | cartpole-swingup | 3 | 789 ± 75 |  |  |
| DrQ, K=M=1 (shift only) | walker-walk | 3 | 249 ± 215 |  |  |
| DrQ, K=M=1 (shift only) | cheetah-run | 3 | 287 ± 43 |  |  |
| DrQ | cartpole-swingup | 3 | 843 ± 6 | 759 ± 92 (DrQ T1) |  |
| DrQ | walker-walk | 3 | 462 ± 255 | 612 ± 164 (DrQ T1) |  |
| DrQ | cheetah-run | 3 | 351 ± 72 | 344 ± 67 (DrQ T1) |  |

## Fraction of the pixel-to-state gap closed

| method | cartpole-swingup | walker-walk | cheetah-run |
|---|---|---|---|
| DrQ, K=M=1 (shift only) | 0.90 | 0.18 | 1.60 |
| DrQ | 0.98 | 0.47 | 2.47 |

## Aggregate over tasks × seeds (score / 1000, 95% stratified bootstrap CI)

| method | IQM | mean |
|---|---|---|
| Pixel SAC | 0.169 [0.150, 0.181] | 0.167 [0.151, 0.180] |
| DrQ, K=M=1 (shift only) | 0.419 [0.319, 0.530] | 0.442 [0.364, 0.536] |
| DrQ | 0.574 [0.411, 0.676] | 0.552 [0.441, 0.643] |
