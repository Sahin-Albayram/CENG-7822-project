# Scores at 100k environment steps

| method | task | n | ours (mean ± std) | published 100k | gap > 2 std |
|---|---|---|---|---|---|
| State SAC | cheetah-run | 3 | 242 ± 22 | 616 ± 18 (CURL T1) | BELOW |
| Pixel SAC | cheetah-run | 3 | 168 ± 23 | 197 ± 15 (CURL T1) |  |
| SAC-AE | cheetah-run | 3 | 299 ± 4 | 252 ± 173 (DrQ T1) |  |
| CURL | cheetah-run | 3 | 225 ± 45 | 299 ± 48 (CURL T1) |  |
| DrQ, K=M=1 (shift only) | cheetah-run | 3 | 287 ± 43 |  |  |
| DrQ | cheetah-run | 3 | 351 ± 72 | 344 ± 67 (DrQ T1) |  |
| DrQ + keypoints + action prediction | cheetah-run | 3 | 215 ± 42 |  |  |

## Fraction of the pixel-to-state gap closed

| method | cartpole-swingup | walker-walk | cheetah-run |
|---|---|---|---|
| SAC-AE | – | – | 1.77 |
| CURL | – | – | 0.78 |
| DrQ, K=M=1 (shift only) | – | – | 1.60 |
| DrQ | – | – | 2.47 |
| DrQ + keypoints + action prediction | – | – | 0.63 |
