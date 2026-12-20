# Scores at 100k environment steps

| method | task | n | ours (mean ± std) | published 100k | gap > 2 std |
|---|---|---|---|---|---|
| State SAC | cartpole-swingup | 3 | 855 ± 17 | 835 ± 22 (CURL T1) |  |
| State SAC | walker-walk | 3 | 859 ± 68 | 891 ± 82 (CURL T1) |  |
| State SAC | cheetah-run | 3 | 242 ± 22 | 616 ± 18 (CURL T1) | BELOW |
| Pixel SAC | cartpole-swingup | 3 | 218 ± 17 | 419 ± 40 (CURL T1) | BELOW |
| Pixel SAC | walker-walk | 3 | 114 ± 25 | 42 ± 12 (CURL T1) | above |
| Pixel SAC | cheetah-run | 3 | 168 ± 23 | 197 ± 15 (CURL T1) |  |
| SAC-AE | cartpole-swingup | 3 | 280 ± 38 | 276 ± 38 (DrQ T1) |  |
| SAC-AE | walker-walk | 3 | 404 ± 81 | 395 ± 58 (DrQ T1) |  |
| SAC-AE | cheetah-run | 3 | 299 ± 4 | 252 ± 173 (DrQ T1) |  |
| CURL | cartpole-swingup | 3 | 715 ± 46 | 582 ± 146 (CURL T1) |  |
| CURL | walker-walk | 3 | 543 ± 136 | 403 ± 24 (CURL T1) | above |
| CURL | cheetah-run | 3 | 225 ± 45 | 299 ± 48 (CURL T1) |  |
| DrQ | cartpole-swingup | 3 | 843 ± 6 | 759 ± 92 (DrQ T1) |  |
| DrQ | walker-walk | 3 | 462 ± 255 | 612 ± 164 (DrQ T1) |  |
| DrQ | cheetah-run | 3 | 351 ± 72 | 344 ± 67 (DrQ T1) |  |

## Fraction of the pixel-to-state gap closed

| method | cartpole-swingup | walker-walk | cheetah-run |
|---|---|---|---|
| SAC-AE | 0.10 | 0.39 | 1.77 |
| CURL | 0.78 | 0.58 | 0.78 |
| DrQ | 0.98 | 0.47 | 2.47 |

## Aggregate over tasks × seeds (score / 1000, 95% stratified bootstrap CI)

| method | IQM | mean |
|---|---|---|
| State SAC | 0.715 [0.692, 0.752] | 0.652 [0.627, 0.681] |
| Pixel SAC | 0.169 [0.150, 0.181] | 0.167 [0.152, 0.180] |
| SAC-AE | 0.304 [0.286, 0.346] | 0.328 [0.291, 0.356] |
| CURL | 0.514 [0.411, 0.604] | 0.494 [0.437, 0.550] |
| DrQ | 0.574 [0.428, 0.700] | 0.552 [0.453, 0.643] |
