# Project diary

Problems we ran into, what they cost, and how we fixed them, newest last. Each entry is dated, says
how the problem showed up, what caused it, the evidence and the fix, and where the files are.
`docs/STUDY_NOTES.md` holds the per-phase study notes; this diary holds the incidents.

---

## 2026-12-14: State SAC far below its published score on cheetah-run (action repeat)

**How it showed up.** In the 100k grid, State SAC should be the upper bound: it sees the true joint
positions and velocities, not images. On cartpole and walker it is: 855 ± 17 and 859 ± 68,
against 835 and 891 published. On cheetah-run it scored **242 ± 22 over 3 seeds, against 616 ± 18
published** (CURL Table 1). It even lost to DrQ (351) and was level with CURL (225), which learn
from pixels. `analysis/aggregate.py` flagged it as more than 2 std below the paper.

| seed | 50k | 100k (final) |
|---|---|---|
| 1 | 147 | 212 |
| 2 | 146 | 263 |
| 3 | 92 | 251 |

**Videos of the bad result** (final evaluation episode at 100k, 256×256, return drawn on the frame):

- Local:
  - `D:/drl2_runs/_archive/state_sac_pixel_action_repeat/cheetah-run/seed1/video_100000.mp4` (return 212)
  - `D:/drl2_runs/_archive/state_sac_pixel_action_repeat/cheetah-run/seed2/video_100000.mp4` (return 263)
  - `D:/drl2_runs/_archive/state_sac_pixel_action_repeat/cheetah-run/seed3/video_100000.mp4` (return 251)
- The same videos in the results package:
  - `results_analysis/videos/final_eval_episodes/state_sac_cheetah-run_seed{1,2,3}.mp4`.
  - The package is `results_analysis.zip` in the Google Drive folder "CENG7822 DRL-2 results
    analysis": https://drive.google.com/drive/folders/1bfb_cnEAnSB7MW52X-NhlpKOZoKDX88w
- The learning curve: `report/figures/curves_cheetah-run.png` (grey line, State SAC).

**Cause.**
- State SAC used the pixel methods' action repeat: cartpole 8, walker 2, cheetah 4 (from
  `configs/tasks.yaml`). The agent picks one action, the environment applies it 4 times, and
  `train.py` makes one gradient update per *agent* step.
- So the 100k environment-step budget gave cheetah only **25,000 updates**. The standard state SAC
  baseline uses action repeat 1, which gives **100,000 updates**: four times as many.
- Action repeat exists for the pixel methods. It makes neighbouring frames differ more and cuts
  rendering cost, and the pixel papers tuned it per task (PlaNet's settings). A state-based agent
  gains nothing from it, and on cheetah, a fast and hard task, the lost updates matter most.

**Evidence.**
1. **All 3 seeds were still rising at 100k.** They went from about 130 at 50k to about 240 at 100k,
   so training was cut off; it had not converged to a bad policy.
2. **The gap follows the action repeat.**
   - Walker has repeat 2, so it got 50k updates and reached the paper's score.
   - Cartpole has repeat 8, so only 12.5k updates, but it is easy and fully solved within 40k
     steps anyway.
   - Cheetah has repeat 4 (25k updates) and is the hardest task: it is the one that failed.
3. **The SAC code is not at fault.** It is the same `SACAgent` that matches the papers on cartpole
   and walker, and that every pixel method builds on.

**Smaller possible contributors** (not changed; to revisit only if the rerun is still low):
- Our learning rate is 1e-3 (from the pixel papers), where the state SAC baseline uses 1e-4.
- Our critic τ is 0.01, where the baseline uses 0.005.
- We update the actor every 2 steps instead of every step.

**Fix (2026-12-14).**
- `configs/state_sac.yaml` now sets `action_repeat: 1` on **all three tasks**, so State SAC is
  consistently the standard baseline and a fair upper bound. One action repeat for some tasks and
  another for others would mix two different baselines.
  - The pixel methods are unchanged: they still take 8 / 2 / 4 from `tasks.yaml`.
- `scripts/run_grid.py`: the time estimate now uses the method's own action repeat. State SAC is
  now about 20 minutes per run instead of 3–12.
- `tests/test_config_logger_utils.py` checks that state SAC gets 1 on every task and that DrQ still
  gets 4 on cheetah.
- The old State SAC runs (all 9) were moved to
  `D:/drl2_runs/_archive/state_sac_pixel_action_repeat/`. That way `run_grid.py` will run State SAC
  again instead of skipping it as done.

**Status when this entry was written.** No State SAC seed had been trained with the new setting. The
cheetah seeds have since been run (next entry); cartpole and walker have not.
- To run what is missing (the grid skips finished runs):

      D:/envs/drl2/python.exe scripts/run_grid.py --methods state_sac

- Then rerun `analysis/plots.py` and `analysis/aggregate.py`.
- Until then, the figures and tables in `report/` and in the Drive package still show the old State
  SAC numbers (action repeat 8 / 2 / 4).

**Expected outcome.** Cheetah should rise towards the published 616. Cartpole and walker should stay
at or near the paper's numbers.

**Lesson.** Settings copied across methods for a fair comparison can be unfair to a method they
were not designed for. Check what each baseline's paper actually used, not only the shared table.

---

## 2026-12-15: State SAC cheetah-run rerun with action repeat 1

Three seeds, 100k environment steps, same settings as before except `action_repeat: 1`.

| seed | action repeat 4 | action repeat 1 | best evaluation in the rerun |
|---|---|---|---|
| 1 | 212 | **655** | 655 at 100k |
| 2 | 263 | **531** | 531 at 100k |
| 3 | 251 | **145** | 359 at 70k |
| mean ± std | 242 ± 22 | **444 ± 217** | |

Published: 616 ± 18 (CURL Table 1).

**What it shows.** Action repeat was a large part of the problem: seeds 1 and 2 more than doubled and
are near the published score. It is not the whole story. Seed 3 learned until 70k-80k (359, 333),
then lost its policy: 149 at 90k and 145 at 100k. Its training episodes dropped too (about 400 at
76k-80k, 69-109 at 88k-96k), so this is a real collapse and not a noisy evaluation.

**Cause of the seed 3 collapse: not known.** The logged losses, alpha and entropy do not blow up. Q
stays near 27 while returns fall, so the critic was probably overestimating the policy. Untested
suspects: learning rate 1e-3, critic tau 0.01, actor update every 2 steps.

**Correction to the entry above.** It states the cause as settled before this test was run. The
action repeat, learning rate and tau given there for the "standard baseline" were also written from
memory, not checked in the CURL paper or its code. Check them before they go in the report.

**Videos** (final evaluation episode at 100k):
- Good: `D:/drl2_runs/state_sac/cheetah-run/seed1/video_100000.mp4`,
  `D:/drl2_runs/state_sac/cheetah-run/seed2/video_100000.mp4`
- Bad: `D:/drl2_runs/state_sac/cheetah-run/seed3/video_100000.mp4`

All three seeds count in the reported mean. Seed 3 is not to be dropped or rerun for a better number.

---

## 2026-12-15: The papers checked. The first State SAC result was probably not a fault

Sources read: CURL paper (arXiv 2004.04136) and code (`MishaLaskin/curl`: `train.py`, `encoder.py`),
DrQ paper (2004.13649), SAC-AE paper (1910.01741), `denisyarats/pytorch_sac`.

**The two papers disagree about State SAC at 100k steps:**

| task | CURL Table 1 | DrQ Table 1 | ours, repeat 8/2/4 | ours, repeat 1 |
|---|---|---|---|---|
| cartpole-swingup | 835 ± 22 | 812 ± 45 | 855 ± 17 | not run |
| walker-walk | 891 ± 82 | 604 ± 317 | 859 ± 68 | not run |
| cheetah-run | 616 ± 18 | **228 ± 95** | **242 ± 22** | 444 ± 217 |

Our first cheetah score agrees with DrQ's. DrQ's own table also has DrQ (344) above State SAC (228)
there, the same order as ours (351 against 242). So State SAC is not always an upper bound at 100k.
Our notes already had the 228 (`STUDY_NOTES.md`, Phase 3), but `analysis/common.py` compares with
CURL's table only, and it was overlooked when the two entries above were written.

**What settings did they use for State SAC?**
- CURL paper: not stated. Its settings table is for the CURL runs (cheetah action repeat 4).
- CURL code: can train from state (`--encoder_type identity`), but no State SAC command is given. Its
  defaults are action repeat 1, lr 1e-3, tau 0.01, actor update every 2 steps. The last three are ours.
- DrQ paper: State SAC's action repeat is not stated. Its benchmark table lists 4 for cheetah.
- `pytorch_sac`: action repeat 1, lr 1e-4, tau 0.005, actor update every step, batch 1024, 5000 random
  steps. This is the "standard baseline" of the first entry; those values are now checked. Neither
  paper says its State SAC row used them.

**Conclusion.** Action repeat changes the cheetah score a lot, and may explain why the papers differ,
but that is an inference: neither states it. The first entry's "Cause", "Expected outcome" and
"Lesson" treat CURL's 616 as the only correct target, which is wrong.

**Also found.** CURL's pixel SAC row is identical at 100k and 500k steps (419, 42, 197 on our tasks),
so it is doubtful as a 100k reference. Our pixel SAC cartpole "BELOW" flag rests on that 419.

---

## 2026-12-15: Test: does raw input scale hold State SAC back on cheetah?

**Question.** The state holds all the information the images show, so why does DrQ (351) beat State SAC
(242) on cheetah at 100k, both at action repeat 4?

**What the logs show.** State SAC is ahead early and then stalls. Mean eval return over 3 seeds:

| env steps | 20k | 30k | 40k | 50k | 60k | 100k |
|---|---|---|---|---|---|---|
| State SAC, repeat 4 | 68 | 120 | 142 | 128 | 124 | 242 |
| DrQ | 0 | 73 | 96 | 197 | 233 | 351 |

**Idea tested.** DrQ's encoder ends in LayerNorm + tanh. State SAC gets raw values: with random
actions, cheetah positions stay below 1 and velocities reach 19. Against the idea: walker's raw
velocities are larger still (up to 48) and State SAC scores 859 there.

**Runs.** New method `state_sac_norm`: running mean / std per state dimension, clipped at 10. Cheetah,
seeds 1-3, 100k steps, repeat 4. All other settings equal the first State SAC runs.

**How to read the result, written before the runs.** Clearly above 242 (all three seeds above the
old best of 263): input scale is part of the cause. Similar to 242: it is not, and DrQ's averaging over
augmentations becomes the more likely reason. In between: 3 seeds cannot decide it. All seeds are
reported either way.

### Result (same day)

3 ok, 0 failed. Eval return at 100k, cheetah, action repeat 4:

| | seed 1 | seed 2 | seed 3 | mean ± std |
|---|---|---|---|---|
| State SAC, raw inputs | 212 | 263 | 251 | 242 ± 22 |
| State SAC, normalised inputs | 319 | 455 | **233** | **335 ± 91** |
| DrQ | 450 | 280 | 323 | 351 ± 72 |

**By the rule written before the runs: undecided.** The mean rose by 93, but seed 3 (233) is below the
old best seed (263).

Mean over seeds during training:

| env steps | 20k | 30k | 40k | 50k | 60k | 100k |
|---|---|---|---|---|---|---|
| raw | 68 | 120 | 142 | 128 | 124 | 242 |
| normalised | 90 | 156 | 190 | 194 | 300 | 335 |
| DrQ | 0 | 73 | 95 | 197 | 233 | 351 |

The normalised mean is above the raw mean at every evaluation after step 0. This comparison was not in
the rule, so it is supporting evidence only. Raw input scale is a likely part of the cause, not a
proven one. Even normalised, State SAC is not shown to be better than DrQ at 100k.

Videos: `D:/drl2_runs/state_sac_norm/cheetah-run/seed{1,2,3}/video_100000.mp4`.

---

## 2026-12-18: Main State SAC result: the original runs, action repeat 8 / 2 / 4

Decided after the papers check, the normalisation test and the literature check (STUDY_NOTES, "Is State
SAC an upper bound?"). The main comparison uses the first nine State SAC runs, at the same action repeat
as the pixel methods, so every method gets the same decisions and updates per task. This choice was made
after seeing all results, so the variants are reported too, as a sensitivity check on cheetah:

| State SAC on cheetah-run, 100k | seeds | mean ± std |
|---|---|---|
| action repeat 4, raw inputs (main) | 212, 263, 251 | 242 ± 22 |
| action repeat 4, normalised inputs | 319, 455, 233 | 335 ± 91 |
| action repeat 1, raw inputs | 655, 531, 145 | 444 ± 217 |

- `configs/state_sac.yaml`: action repeat back to tasks.yaml (8 / 2 / 4).
- Runs: main ones back in `D:/drl2_runs/state_sac/`. Variants in `D:/drl2_runs/_sensitivity/`
  (`state_sac_action_repeat1/`, `state_sac_norm/`), so the analysis scripts do not pick them up.
- Video paths in the entries above have moved accordingly: `state_sac/cheetah-run/seedN` from
  2026-12-15 is now `_sensitivity/state_sac_action_repeat1/cheetah-run/seedN`, and
  `_archive/state_sac_pixel_action_repeat/` is now `state_sac/`.

---

## 2026-12-20: Keypoint extension: a GPU fault found before the first run, and the pilot

**What is new.** `drq_kp` (DrQ with spatial-softmax keypoints) and `drq_kp_ssl` (plus a loss that predicts
the next image change). Formulas: `drl2/networks.py` KeypointEncoder and `drl2/drq_kp.py`.

**Problem 1: NaN.** Training gave NaN at step 1 or 2, on the GPU only. Cause: `f @ heat.t()` is run by torch
as one matrix product with more than 10^6 rows, and on machine A (ROCm 7.2.1) part of its output is never
written, so whatever was in memory leaks in. Found by filling GPU memory with NaN, freeing it, and running
each operation alone: only this product failed. **The operations DrQ uses passed the same test** (its full
encoder, forward and backward, at batch 1024), so there is no sign that the finished runs are affected. Fix: a batched
product (`torch.bmm`). Regression test: `DRL2_GPU_TESTS=1 pytest tests/test_drq_kp.py -k gpu`.

**Problem 2: useless starting point.** With raw heatmaps and temperature 0.1 the softmax was almost uniform
(spread 0.83, where uniform is 0.82), so all keypoints sat near the centre. Fix: standardise each heatmap,
temperature 0.3 (spread 0.50).

**Problem 3: the self-supervised loss learned nothing.** It stayed at exactly 1.000. The image changes are tiny
numbers, so Adam's first steps overshot and the predictor fell back to "no change". Fix: predict the change
divided by its rms (same loss, better scale). On real frames it then fell steadily, to 0.979 after 150 updates.

**Cost.** Each frame is encoded separately: 0.36 s per update against 0.11 s for DrQ, ~2.4 h per cheetah run.

**Pilot.** cheetah-run, seed 1, both variants. Cheetah because DrQ is far from the maximum there (351) while it is at
843 on cartpole; walker has a wider spread between seeds (+-255) and takes twice as long.

**How the pilot will be read (written before the runs).** One seed cannot show that a method is better: DrQ's own
seeds on cheetah are 450, 280 and 323. The pilot only decides whether more seeds are worth running:
- *Keypoints work* if the share on the body (`analysis/keypoint_view.py`) is at least 1.5 times that of the same
  run's untrained encoder (`ckpt_0.pt`). Random positions are too easy a reference: in a trial, an untrained encoder
  already had 38% on the body against 21% at random, because the body stands out from the background.
- *Return*: below 280 (DrQ's worst seed) = warning sign; 280-450 = same range as DrQ; above 450 = promising.
- *Self-supervised loss works* if `ssl_loss` falls clearly below 1.0 (1.0 = predicting no change).

**Pilot result (same day, both runs exit 0, 2h07 each).** Return at 100k env steps, 10 episodes, one seed:

| | 20k | 50k | 80k | 100k |
|---|---|---|---|---|
| `drq_kp` | 2 | 106 | 117 | **184** |
| `drq_kp_ssl` | 116 | 231 | 267 | **243** |
| DrQ seeds 1 / 2 / 3 | 1 / 0 / 0 | 173 / 225 / 194 | 403 / 254 / 274 | **450 / 280 / 323** |

Read by the rules above:
- *Return*: both below 280 = **warning sign for both**.
- *Keypoints*: **rule not met.** On-body share 60% (`drq_kp`) and 55% (`drq_kp_ssl`) against 69% for `ckpt_0.pt`.
  The rule was badly set: 1.5 x 69% is above 100%, so it could not be met. It was based on a trial with 38%.
  `ckpt_0.pt` was also measured on its own episode, where the robot hardly moves. Repeated on the same frames
  (trained agent acts, 3 episodes; `--policy-ckpt final.pt`): untrained 77-79%, trained 57-60% and 54-56%. So training
  *lowered* the share; the failure does not come from the bad threshold.
- *Self-supervised loss*: **met**, 0.65 at the end.

What the pictures show: before training most keypoints are bunched on the torso; afterwards they spread out and move
more (2.4-2.7 px -> 3.6-4.3 px), but many float in the empty space between the legs. Possible reason, not tested: the
heatmaps stay wide (spread 0.35-0.44, where 0 is one point and 0.82 is uniform), and the mean of a wide heatmap that
covers both legs lies between them.

`drq_kp_ssl` was above `drq_kp` at every evaluation from 20k on, but with one seed this can be chance.

**Heatmaps (`analysis/heatmap_view.py`): the maps look at the body, the averaging loses it.** Share of the softmax
weight on the body (trained agent's episode, 100 steps; about 21% at random): untrained 65% (on the ssl run's frames),
`drq_kp` 76%, `drq_kp_ssl` 74%. The keypoints themselves are on the body only 60% and 55% of the time. Many trained maps
have two separate peaks, e.g. a back foot and a front foot, and mu is their mean, in the empty space between. This
supports the "possible reason" above; that it is also why the return is low is not shown. 4-5 of the 16 maps sit on the floor.

**SAC-AE grid** (9 runs, seeds 1-3), on the user's go. Started twice and stopped by the agent after ~3 minutes each:
GPU memory reached 17 GB on the 16 GB card (4.6 GB in system RAM). Cause: the scalar from `F.mse_loss` keeps the
image-sized buffer it was computed in (32.5 MB), and `train.py` keeps all metrics until the next log line (500 updates
on walker). Fix: copy the scalar (`drl2/sac_ae.py`), so the maths is unchanged. Peak in a 250-update test: 8.9 GB and
growing before, flat 0.8 GB after. Only SAC-AE logs an image-sized loss this way; finished runs are not affected.
Regression test: `test_metrics_do_not_hold_image_sized_buffers`. The partial runs were set aside by the grid runner;
the third start counts.

**SAC-AE result** (9 runs, exit 0, 14:59-19:04, commit 125944b, clean tree). Mean +- std of 3 seeds at 100k env steps:
cartpole 280 +- 38 (published 276 +- 38), walker 404 +- 81 (395 +- 58), cheetah 299 +- 4 (252 +- 173); published numbers
from DrQ T1. All three agree with the published ones. IQM 0.304 [0.286, 0.346]: above Pixel SAC (0.169), below CURL (0.514) and
DrQ (0.574). Measured times: cartpole 11 min, cheetah 23 min, walker 47 min. With this all five planned methods are
complete at 3 seeds x 3 tasks. Open: cheetah "gap closed" values above 1 only reflect our low State SAC there (242).

## 2026-12-22: Third keypoint variant: predict the action (`drq_kp_inv`)

**Why.** The loss of `drq_kp_ssl` predicts the image change, so it would reward keypoints for following a moving
background. Predicting which action was taken (inverse dynamics, the argument of Pathak et al. 2017) does not: only
what the robot controls helps. The user asked for this variant and one test run (cheetah-run, seed 1).

**What.** g gets only keypoint positions and motions (3 frames of o_t plus the next frame), not the features phi, so the
action must be readable from where the keypoints are. The critic never sees the next frame (tested). Everything else,
including lambda = 0.1, is as in `drq_kp_ssl`.

**Checks before the run.** The loss falls when an artificial spot is moved by the action and stays near 1 when the action is
unrelated. On real cheetah frames with random actions it fell from 1.00 to 0.71 in 150 updates. No NaN, 8 GB, 0.38 s per
update. The weighted gradient of the new loss in the trunk was 0.3 to 2.6 times the critic's in this early phase, where
the critic loss is tiny; not tuned.

**How the run will be read (written before the run).** One seed again, so only a hint:
- *Loss works* if `ssl_loss` ends clearly below 1.0 AND rises when the next frame's keypoints are replaced by the current
  ones (otherwise g only guesses the policy).
- *Keypoints on the robot* (main question): heat on the body, trained agent's own episodes, eval seeds 3-5. Better if at
  least 85%, against 76% (`drq_kp`) and 74% (`drq_kp_ssl`), which were measured on seed 3 only and will be measured again.
- *Return*: the same bands as on 2026-12-20: below 280 warning, 280-450 DrQ's range, above 450 promising.
- The background is clean here, so this run cannot show robustness to a noisy background.

**Result** (exit 0, 16:47-19:21, commit 12b6d56). One seed, cheetah-run seed 1, return at 100k env steps:

| Method | Return | Heat on body (eval seeds 3 / 4 / 5) | Keypoints on body | Maps with >= 85% / < 20% of heat on body |
|---|---|---|---|---|
| untrained encoder (frames of the `drq_kp_inv` agent) | - | 65 / 64 / 65% | 78 / 77 / 78% | 9 / 5-6 |
| `drq_kp` | 184 | 76 / 76 / 76% | 60 / 58 / 57% | 11 / 2 |
| `drq_kp_ssl` | 243 | 74 / 75 / 74% | 55 / 56 / 54% | 11 / 3 |
| `drq_kp_inv` | **273** | 73 / 75 / 73% | 60 / 78 / 62% | 11-12 / 4 |
| DrQ seeds 1 / 2 / 3 | 450 / 280 / 323 | - | - | - |

Read by the rules above:
- *Loss works*: **met.** `ssl_loss` ends at 0.16 on replay batches. With the final policy (`analysis/inverse_check.py`, 10
  episodes, sampled actions) it is 0.29, and 1.42 with the next frame frozen. Frozen inputs are unusual for g, so part of that
  rise is not evidence. Fairer test: new MLPs trained with / without the motion after the action score 0.31 / 0.45 on unseen
  episodes. So the motion is used, but most of the action can be guessed from the current pose (the weak point expected).
- *Keypoints on the robot*: **not met.** 73-75%, not 85%, and no better than the other two variants. The 78% of
  keypoints on eval seed 4 comes from the pose: there the robot has fallen on its nose and the keypoints bunch around it.
- *Return*: 273 = **warning band** (below 280).

The heatmaps are split: 11 of 16 lie almost fully on the body, 4 lie on the floor or background. The new loss has no term
that pushes a map off the background; g can simply ignore a useless map. Maps on both a front and a back limb
(k = 0, 3) still give a mean in the empty space. The variants' order (184 < 243 < 273) is within the spread of DrQ's seeds.

**Would the spread of the heatmaps help? CPU check, no training (`analysis/spread_check.py`).** Adopted idea: Monkey-Net
(Siarohin et al. 2019, arXiv:1812.08861) and B-KinD (Sun et al. 2022, arXiv:2112.05121) use the covariance of the keypoint heatmap;
B-KinD also uses the peak height. Small MLPs read the true joint angles and velocities from the keypoint vector. 6000 frames,
the same for all encoders, 4 folds by episode. Error = MSE / variance (1 = predicting the mean):

| Joint angles / velocities | pos | pos+cov | pos+cov+peak | h (with phi) | h+cov | h+cov+peak |
|---|---|---|---|---|---|---|
| `drq_kp` | .340 / .371 | .296 / .366 | .292 / .390 | .193 / .408 | .194 / .365 | .200 / .369 |
| `drq_kp_ssl` | .343 / .376 | .277 / .347 | .267 / .348 | .175 / .385 | .167 / .331 | .186 / .341 |
| `drq_kp_inv` | .273 / .335 | .208 / .313 | .219 / .327 | .160 / .360 | .143 / .314 | .155 / .312 |
| untrained | .905 / .850 | .665 / .692 | .665 / .686 | .865 / .849 | .670 / .698 | .670 / .710 |

Rule (in the script, written before the run): with phi, at least 10% lower angle or velocity error on average over the three trained
encoders, and lower for each. **Met by cov, through the velocities**: -11%, -14%, -13% (lower in all 12 encoder-fold pairs).
Angles: only -5% on average and not for `drq_kp`, so phi already holds most of that. The peak height adds nothing useful.
Likely reason, not tested: phi comes from the newest frame only, while cov enters with its change over time.
Limits: h alone is worse than pos on velocities, so the MLPs overfit with many inputs at this data size and part of a difference
may be the MLP; one training seed per encoder; and a better read-out need not raise the return (State SAC has the exact state
and got 242 here).

**Two runs started on the user's go, one after the other:** `drq_km1` (3 tasks x 3 seeds), then `drq_kp_inv_cov` (cheetah-run,
seed 1). `drq_kp_inv_cov` = `drq_kp_inv`, and the critic and actor also get the covariance of each heatmap and its change (144 more
numbers); no peak height; the action prediction is unchanged. Checks: tests pass; on the GPU after NaN-poisoned memory all
numbers are finite and equal the CPU's to 2e-4; 0.38 s/update, 8 GB (`drq_km1`: 0.085 s, 1.9 GB).

How they will be read (written before the runs):
- *`drq_km1`*: per task, share of the Pixel SAC -> DrQ gap closed by the shift alone, (km1 - pixel) / (DrQ - pixel), plus the single seeds.
  At least 80% = the shift does most of it; at most 50% = averaging matters much. A task whose km1 and DrQ seeds overlap
  shows no measurable effect of averaging (expected on walker, where DrQ's seeds are 525, 122, 738).
- *`drq_kp_inv_cov`*: one seed, a hint only. Return: below 280 warning, 280-450 DrQ's range, above 450 promising. The
  difference to `drq_kp_inv` (273) counts as a hint only if larger than 85, half the range of DrQ's seeds. Also repeat the read-out
  check (`spread_check.py`): is h now better on velocities than h of `drq_kp_inv` (0.360)?

## 2026-12-23: Results of `drq_km1` and `drq_kp_inv_cov`

Both exit 0 (20:57-02:12 and 02:13-04:50), commit 3490ee6, clean tree. Measured times of `drq_km1`: cartpole 15, cheetah 30, walker 60 min.

**`drq_km1` (DrQ with one shift, no averaging)**, return at 100k, seeds 1 / 2 / 3 (table and curves: `results_100k_ablation`, `ablation_km1_*`):

| | Pixel SAC | shift only (K=M=1) | DrQ (K=M=2) | gap closed by the shift |
|---|---|---|---|---|
| cartpole | 218 +- 17 (241 / 204 / 208) | 789 +- 75 (873 / 690 / 803) | 843 +- 6 (836 / 850 / 843) | 91% |
| walker | 114 +- 25 (124 / 139 / 79) | 249 +- 215 (546 / 157 / 45) | 462 +- 255 (525 / 122 / 738) | 39% |
| cheetah | 168 +- 23 (181 / 187 / 135) | 287 +- 43 (226 / 313 / 321) | 351 +- 72 (450 / 280 / 323) | 65% |
| IQM (score / 1000) | 0.169 [0.150, 0.181] | 0.419 [0.319, 0.530] | 0.574 [0.411, 0.676] | |

By the rules: cartpole "the shift does most of it"; walker's 39% is in the "averaging matters" band and cheetah's 65% in neither, but
the seeds of `drq_km1` and DrQ overlap on **all three tasks**, so no effect of averaging is measurable on any single task. The mean is lower without
averaging on all three, and the IQM intervals overlap. On walker, shift only overlaps with Pixel SAC as well (2 of 3 seeds did not learn).
Mean of the ten evaluations 10k-100k instead of the last one: shares 94%, 44%, 26%; cheetah depends on the measure.

**`drq_kp_inv_cov` (keypoints + covariance), cheetah seed 1: 245**, against 273 without the covariance. Warning band (< 280); the difference (-28) is
smaller than 85, so no effect shown. At 20k it had not started to learn (1.3; `drq_kp_inv` 157).
- Read-out: velocities from h 0.328 against 0.355-0.360 for `drq_kp_inv` (-8 to -9%; lower in 3 of 4 folds); angles equal
  (0.161). So the extra information arrives, but the return does not follow, as with State SAC (242).
- Heat on the body 77% (all 3 eval seeds; `drq_kp_inv` 73-75%), keypoints on the body 55-61%, 4 of 16 maps on the floor. Same picture.
- Action loss 0.195 at the end; final policy 0.40, frozen next frame 1.55; new MLPs 0.41 with / 0.60 without the motion.

**Keypoint line so far** (one seed each): 184, 243, 273, 245 against DrQ 450 / 280 / 323. All four are below DrQ's lowest seed. Better readable
keypoints did not give a higher return. Whether 100k steps, the seed or the bottleneck itself is the reason is not tested.

**Next, on the user's go: `drq_kp_inv` on cheetah-run, seeds 2 and 3** (about 5 h), so that the extension also has three seeds. No code change that
touches this variant since seed 1 (the covariance is off for it). How they will be read (written before the runs):
- Report mean +- std and the three seeds next to DrQ (450 / 280 / 323), `drq_km1` (226 / 313 / 321) and Pixel SAC (181 / 187 / 135).
- All three seeds below 280, DrQ's lowest: keypoints score lower than DrQ on cheetah at 100k. Any seed at 280 or more: the ranges overlap, no
  difference shown. All three above 450: better than DrQ. The same non-overlap test against Pixel SAC: all three above 187 = better than Pixel SAC.
- Caveat to state with it: this variant was chosen because its seed 1 was the best of four variants, so seed 1 may flatter it;
  also give the mean of seeds 2 and 3 alone.

### Result of `drq_kp_inv`, seeds 2 and 3

Both exit 0 (07:24-12:34), commit 33292c7, clean tree. Return at 100k on cheetah-run (`keypoints_curves_cheetah-run`, `results_100k_keypoints`):

| | seeds 1 / 2 / 3 | mean +- std |
|---|---|---|
| Pixel SAC | 181 / 187 / 135 | 168 +- 23 |
| **DrQ + keypoints + action prediction** | **273 / 194 / 177** | **215 +- 42** (seeds 2 and 3 alone: 186) |
| DrQ, shift only | 226 / 313 / 321 | 287 +- 43 |
| DrQ | 450 / 280 / 323 | 351 +- 72 |

- By the rule: all three below 280, so **keypoints score lower than DrQ on cheetah at 100k**. The separation is narrow: best keypoint seed 273,
  worst DrQ seed 280, three seeds each. Mean of the ten evaluations: 187 / 122 / 131 against DrQ 244 / 148 / 164, which overlap.
- Not shown to be better than Pixel SAC (177 < 187, ranges overlap), nor different from shift only (273 > 226, overlap).
- Seed 1 was indeed flattering: it was the best of four variants, and the two new seeds average 87 lower. So the ranking of the four
  one-seed variants (184 / 243 / 273 / 245) should not be read as a ranking.
- The loss works in all seeds (final policy, 1.0 = guessing the mean action): real 0.29 / 0.46 / 0.40, frozen next frame 1.42 / 1.59 / 1.46; new
  MLPs with motion 0.31 / 0.49 / 0.32, without 0.45 / 0.63 / 0.47.
- Heat on the body (eval seed 3): seed 2 85%, seed 3 63% (untrained 64-65%). Seed 2 has the highest share and a low return, so heat on the body does not
  go with return here.
- Not tested: whether the bottleneck (keypoints instead of the full feature map), the extra loss or the short training is the reason.

### CPU check: how much does a small shift of the image change the critic's value? (`analysis/shift_check.py`)

Question from the user: does DrQ work because the shift stops the encoder from overfitting? No training; the saved final models, 600 common states per task,
8 random shifts of up to 4 px. Sensitivity = RMS change of Q under a shift / std of Q over states (mean of 3 seeds [each seed]):

| | cartpole | walker | cheetah |
|---|---|---|---|
| Pixel SAC (no shift) | 0.93 [0.78 0.94 1.06] | 0.86 [0.79 1.14 0.64] | 0.55 [0.59 0.48 0.58] |
| SAC-AE (no shift) | 0.88 [0.98 0.82 0.85] | 0.87 [1.00 0.85 0.77] | 0.55 [0.53 0.57 0.56] |
| DrQ, shift only | 0.08 [0.07 0.08 0.08] | 0.15 [0.18 0.19 0.08] | 0.06 [0.06 0.05 0.07] |
| DrQ | 0.08 [0.08 0.09 0.07] | 0.13 [0.07 0.11 0.20] | 0.05 [0.05 0.05 0.06] |
| keypoints + action prediction | | | 0.01 [0.01 0.01 0.01] |

- Rule (in the script, written before the run) **met on all three tasks**: every Pixel SAC seed is above every seed of the two shift-trained methods.
- The ratio mixes two things. RMS change of Q alone, Pixel SAC against DrQ: 6.5 / 4.6 cartpole, 4.2 / 1.6 walker, 6.6 / 0.85 cheetah. On cartpole most of the
  difference is that DrQ separates states much better (std of Q 56 against 7), not that its Q moves less.
- On the frames of the model's own method only, the order stays (Pixel SAC 0.87 / 0.88 / 0.78, DrQ 0.10 / 0.29 / 0.23).
- One shift is enough: `drq_km1` equals DrQ, so averaging adds no further tolerance to shifts here.
- **Tolerance to shifts does not decide the return by itself.** SAC-AE is as sensitive as Pixel SAC but gets 299 on cheetah (Pixel SAC 168); the keypoint
  agent is the least sensitive and gets 215 (DrQ 351). Why the keypoint critic is that insensitive was not examined.
- Limits: DrQ was trained to ignore shifts, so its low value is expected. This is not a direct measure of overfitting, which would need the replay buffers (not saved).
- `load_agent` now treats a missing `normalize_obs` in the older saved configs as off, as they were trained. The check takes about 5 min.

### Next, on the user's go: `drq_cutout` = DrQ + partial masking, cheetah-run, seeds 1-3 (about 2.4 h)

Question: DrQ's shift stops the encoder from relying on exact pixels. Does also hiding a part of the image add something?
- Each view is shifted as in DrQ, then with probability 0.5 loses one black box (2-33% of the image, the same place in all 3 frames). These are the cutout
  settings of DrQ App. E (kornia RandomErasing(p=0.5) defaults). `cutout_p` is the only setting that differs from DrQ. Target and critic views, and the actor's
  view, are all cut; acting is not.
- Known before: cutout alone is much weaker than crop (RAD Fig. 2a, walker 500k: 215 against 920), crop then cutout 855. DrQ App. E finds shifts best. No published
  shift + cutout result at 100k on cheetah was found.
- Checks: all tests pass (one new test was too strict and was corrected, not the code); GPU 0.102 s/update against 0.100 for DrQ, 3.7 GB.

How it will be read (written before the runs), against DrQ's seeds 450 / 280 / 323:
- All three seeds above 450: better than DrQ. All three below 280: worse. Otherwise the ranges overlap and no difference is shown.
- Also report mean +- std, the mean of the ten evaluations (DrQ 244 / 148 / 164), and Pixel SAC (181 / 187 / 135) as the floor.
- My expectation: about equal to DrQ or a little lower.

### Result of `drq_cutout`, seeds 1-3

All exit 0 (16:28-18:54), commit a4ee5b0, clean tree. Return on cheetah-run (`variants_cheetah-run`):

| | seeds 1 / 2 / 3 at 100k | mean +- std | mean of the ten evaluations, per seed |
|---|---|---|---|
| Pixel SAC | 181 / 187 / 135 | 168 +- 23 | 136 / 151 / 116 |
| DrQ, shift only | 226 / 313 / 321 | 287 +- 43 | 146 / 146 / 151 |
| **DrQ + cutout** | **281 / 340 / 277** | **299 +- 29** | 193 / 152 / 111 |
| DrQ | 450 / 280 / 323 | 351 +- 72 | 244 / 148 / 164 |

- By the rule: the ranges overlap, so **no difference from DrQ is shown**, in either direction. The mean is 52 lower, but that comes mostly from DrQ's one
  seed at 450; the other two DrQ seeds (280, 323) lie inside the cutout range. The mean of the ten evaluations overlaps too.
- Every cutout seed is above every Pixel SAC seed at 100k. This does not credit the cutout: the shift, K and M are in it as well.
- Also not different from shift only. The smaller spread than DrQ (29 against 72) is from three seeds and is not evidence of more stable training.
- Seed 3 learned late (return about 1 at 40k), as seen before in other runs. No loss diverged.
- As expected before the run (equal or a little lower). Only the DrQ paper's cutout settings and one task were tried; a smaller box was not.

### Next, on the user's go: `drq_mlr` = DrQ + masking prediction, cheetah-run, seed 1 only (about 2 h)

Question: cutout only hides a part of the image. Does it help if the encoder must also predict the features of the full image from the masked one?
- Method: the auxiliary loss of MLR (Yu et al. 2022, arXiv:2201.12096), `drl2/drq_mlr.py`. Sequences of 16 observations, half of a 10 x 10 grid hidden for 8
  steps at a time, a small transformer that also reads the actions, target = features of the full images from the slow target encoder, cosine loss.
  The DrQ update itself is unchanged (tested: same seed, same critic step).
- Differences from the paper: base is DrQ instead of their CURL-like baseline; DrQ's shift instead of crop + intensity; our lr (1e-3, loss 5e-4) where the
  paper uses 2e-4 and 1e-4 on cheetah; 84 px. The paper's cheetah gain at 100k: 399 to 482 in its main table, 438 to 495 in its ablations.
- The paper's warm-up formula (eq. 14), taken literally, peaks at lr / sqrt(6000). The authors' code ramps to the full lr at 6000 updates; we follow the code.
- Checks: all tests pass. In the real training loop the first version took 1.5 s per update against 0.30 s in an isolated benchmark: 1.7 GB of GPU memory had
  spilled into RAM. Fixed by passing the sequences in 2 parts (same gradient, tested): 0.30 s per step, no spill.
- Known before: at the start all target features point almost the same way (`mlr_base`, the loss of a constant answer, is about 0.0002 on random-policy
  images). So a low loss early on means nothing.

How it will be read (written before the run). One seed cannot show that the method is better, only whether seeds 2 and 3 are worth 4 h:
- Return at 100k at or above 280 (DrQ's worst seed): worth running seeds 2 and 3. Below 187 (Pixel SAC's best seed): stop. In between: probably not.
- The loss counts as working only if at the end `mlr_loss` < 0.7 * `mlr_base` and `mlr_base` > 0.05 (not collapsed).
- Later, with three seeds, the same rule as for cutout: all above 450 better, all below 280 worse, otherwise no difference shown.

### Result of `drq_mlr`, seed 1 (one seed: a hint, not a result)

Exit 0 (21:12-23:11, 1h58m), commit d5a6e33, clean tree, no slow-down during the run, 3.7 GB.

| cheetah-run | at 100k | mean of the ten evaluations |
|---|---|---|
| **DrQ + masking prediction, seed 1** | **344** | **216** |
| DrQ, seeds 1 / 2 / 3 | 450 / 280 / 323 (mean 351) | 244 / 148 / 164 (mean 185) |
| DrQ + cutout | 281 / 340 / 277 (mean 299) | 193 / 152 / 111 (mean 152) |

- By the rule (>= 280): **seeds 2 and 3 are worth running** (about 4 h). It lies inside DrQ's range, so nothing is shown about better or worse. `drq_kp_inv` also
  looked best at seed 1 (273) and its next two seeds averaged 186.
- The loss worked by the rule: over the last 10k steps `mlr_loss` 0.020 against 0.380 for the best constant answer (`mlr_base`), so no collapse. The feared
  start (`mlr_base` 0.0002) passed by itself: 0.13 at 11k, 0.46 at 17k.
- `analysis/mask_check.py` (600 common states, half of each image black, no other time steps; feature error 0 = as from the full image, 1 = mean answer):

| | feature error | Q error |
|---|---|---|
| DrQ, seeds 1 / 2 / 3 | 2.36 / 1.59 / 1.16 | 1.68 / 1.06 / 0.72 |
| DrQ + cutout, seeds 1 / 2 / 3 | 0.28 / 0.30 / 0.32 | 0.14 / 0.14 / 0.17 |
| DrQ + masking prediction, seed 1 | 0.17 | 0.20 |

- So plain DrQ breaks when half of the image is hidden; both other methods learned to cope. Expected, they were trained on hidden parts. But cutout copes and
  does not score higher than DrQ, so **coping with hidden parts does not by itself raise the return**.

### Result of `drq_mlr`, seeds 1-3

Seeds 2 and 3 on 2026-12-24, 07:20-11:18, exit 0, commit 86adeda, clean tree (same training code as seed 1, d5a6e33).

| cheetah-run | seeds 1 / 2 / 3 at 100k | mean +- std | mean of the ten evaluations, per seed |
|---|---|---|---|
| Pixel SAC | 181 / 187 / 135 | 168 +- 23 | 136 / 151 / 116 |
| DrQ + cutout | 281 / 340 / 277 | 299 +- 29 | 193 / 152 / 111 |
| **DrQ + masking prediction** | **344 / 278 / 308** | **310 +- 27** | 216 / 173 / 145 (mean 178) |
| DrQ | 450 / 280 / 323 | 351 +- 72 | 244 / 148 / 164 (mean 185) |

- By the rule: the ranges overlap, so **no difference from DrQ is shown**. This is not proof that the two are equal: three seeds are too few for that.
- Note on the rule: after seed 1 (344) neither "all above 450" nor "all below 280" was possible any more, so seeds 2 and 3 could not change this verdict.
  What they gave is the mean, the spread and the check that seed 1 was not a lucky exception.
- Seed 1 was again the best of the three. The smaller spread than DrQ (27 against 72) comes from three seeds and DrQ's one seed at 450; not evidence.
- Every seed is above every Pixel SAC seed. Not credit to the masking alone: shift, K and M are in it as well.
- The paper reports a gain on cheetah at 100k (399 to 482). We did not reproduce a gain, but our setting differs (DrQ base, shift, other lr, 84 px).
- The loss worked in all seeds: `mlr_loss` / `mlr_base` over the last 10k steps 0.020 / 0.380, 0.021 / 0.318, 0.028 / 0.480. No collapse.
- Mask check, seeds 1 / 2 / 3: feature error 0.17 / 0.26 / 0.34, Q error 0.20 / 0.21 / 0.37. Far below DrQ (1.16-2.36), about the same as cutout. So the
  low 0.17 of seed 1 was not typical, and two methods that cope with hidden parts both fail to show a higher return than DrQ.
- Seed 2 fell from 330 at 90k to 278 at 100k with a large spread between its episodes (std 144); seed 3 was near 1 until 30k (late start, seen before).
- Cost: about 2 h per run against about 0.8 h for DrQ.

### Next, on the user's go: `drq_vsimba` = DrQ with V-Simba's network, cheetah-run, seed 1 only (about 2.2 h)

Question: all variants so far changed the images, the losses or the encoder's output. Does a different network help DrQ?
- Method: `drl2/drq_vsimba.py`, the layers of V-Simba (Kim et al. 2026, arXiv:2608.07870) and its weight decay (AdamW, 0.01). Many LayerNorms, residual blocks,
  an encoder that ends in 800 numbers instead of 39,200. V-Simba itself uses DrQ's random shift (pad 4) and has no decoder and no auxiliary loss.
- Everything else is DrQ: shift, K = M = 2, squared critic loss, lr 1e-3, batch 512, target networks, min of two Qs. Left out on purpose: 101-value critic,
  reward scaling, 3-step targets, lr 1e-4, batch 256. So a change in return can be credited to network + weight decay.
- Size: 9.64 M trained parameters against 7.28 M for DrQ. The encoder is small (38 k), but each Q-head has 4.68 M. (Encoder + actor + ONE head = 4.96 M, the
  5.0 M of the paper.)
- Checks: 9 new tests; the refactored SAC class gives the same numbers as before for drq, state_sac and curl; GPU equals CPU at training size.
- Speed: first version over 0.4 s per step. LayerNorm over the 9 channels of each pixel took 76 ms and the 1x1 layers 40 ms on this card; written out differently
  (same maths, tested) 7 and 9 ms. Now 0.31 s per step against 0.12 for DrQ. The paper's "faster than DrQ-v2" does not hold on machine A.
- Known before: lr 1e-3 is ten times V-Simba's. In a 120-update trial the mean Q jumped to about -6.5 in the first updates (DrQ: 0.7). Bootstrapping forgets
  such an offset slowly. If the run fails, this is the first suspect, and the run then says little about the network itself.

How it will be read (written before the run), against DrQ's seeds 450 / 280 / 323:
- Return at 100k at or above 280: worth running seeds 2 and 3. Below 187 (Pixel SAC's best seed): not with these settings. In between: probably not.
- One seed cannot show that the network is better. With three seeds the same rule as before: all above 450 better, all below 280 worse, otherwise no difference shown.

### Result of `drq_vsimba`, seed 1

2026-12-24, 12:38-14:46 (2 h 07 min), exit 0, commit 000855a.

| cheetah-run | return at 100k | 80k / 90k | mean of the ten evaluations |
|---|---|---|---|
| **DrQ + V-Simba network, seed 1** | **310** | 315 / 331 | 178 |
| DrQ, seeds 1 / 2 / 3 | 450 / 280 / 323 (mean 351) | 403 / 453, 254 / 251, 274 / 287 | 244 / 148 / 164 (mean 185) |

- By the rule above, 310 is at or above 280. It is inside DrQ's range, so there is **no sign that the network helps or hurts**. One seed.
- Flaw in the rule, the same one as for `drq_mlr`: with seed 1 at 310, neither "all above 450" nor "all below 280" is possible any more. Seeds 2 and 3 could
  give the mean and the spread, but could not change the verdict "no difference shown". For later variants, look at this before spending the runs.
- The last evaluation was uneven: ten episodes from 78 to 388 (std 103), after std 12 and 18 at 80k and 90k.
- The early Q offset (about -8 at 5-6k steps) went away; mean Q 50 at the end, DrQ 48-71. So lr 1e-3 did not stop it from learning. Whether 1e-4 is better is untested.
- Cost: 2 h 07 min against about 0.8 h for DrQ.
- Started with `--ignore_gpu_check`: a profiling script of ours had exited but still held GPU memory in the driver. Speed was normal for the whole run.
- This tests V-Simba's network and weight decay only, not V-Simba: its critic with 101 values, reward scaling, 3-step targets, lr 1e-4 and batch 256 were left out.

### Next, asked by the user: `drq_vsimba` with lr 1e-4 instead of 1e-3, cheetah-run, seed 1, 20k steps only

Only `lr` changes (actor, critic, encoder). Output in `D:/drl2_runs/_sensitivity/drq_vsimba_lr1e-4`, so the analysis scripts do not pick it up.
Written before the run:
- The return at 20k says nothing: with lr 1e-3 it was 0.2, DrQ's three seeds 0.1-1.0. All of them start to score after 20k.
- What to compare, at the same steps: the mean Q (lr 1e-3: -8.0 at 5k, still -2.4 at 20k; DrQ seed 1: 0.7 and 7.4), the entropy (lr 1e-3: -10.4 at 5k and
  -1.3 until 10k, so the policy was far less random than DrQ's 3.7-4.1) and the critic loss.
- Lower lr removes the jump if the mean Q stays near or above 0 and the entropy near 4 from the start. That would show a healthier start, not a higher score.

### Result of the short run: `drq_vsimba` with lr 1e-4, 20k steps, seed 1

2026-12-24, about 22 min, exit 0. Values are means over the 1000 env steps before the given step.

| step | mean Q: lr 1e-3 / **lr 1e-4** / DrQ seed 1 | entropy: lr 1e-3 / **lr 1e-4** / DrQ seed 1 |
|---|---|---|
| 5k | -8.0 / **-1.7** / 0.7 | -10.4 / **0.0** / 3.7 |
| 6k | -8.1 / **-1.1** / 1.3 | -1.3 / **3.7** / 4.1 |
| 10k | -8.1 / **0.9** / 3.1 | -1.3 / **4.0** / 4.1 |
| 15k | -5.0 / **3.3** / 5.3 | 4.0 / **4.0** / 4.0 |
| 20k | -2.4 / **5.5** / 7.4 | 4.0 / **4.0** / 4.0 |

- The jump is much smaller, not gone: Q starts at -1.7 and is above 0 from 9k; the entropy is low only in the first 1000 steps. With lr 1e-3, Q was still
  negative at 20k. So the high lr caused most of the bad start (same seed, only lr changed; one seed).
- Return at 20k: 6.0 (lr 1e-3: 0.2; DrQ 0.1-1.0). All of these are near zero; not a difference in skill.
- It does not show that lr 1e-4 ends higher at 100k. The lr 1e-3 run got over its bad start and reached 310.

### Next, on the user's go: `drq_vsimba` with lr 1e-4, cheetah-run, seed 1, full 100k steps (about 2.1 h)

Starts from zero (the 20k run cannot be resumed). Only `lr` differs from the finished `drq_vsimba` run (310). Output in
`D:/drl2_runs/_sensitivity/drq_vsimba_lr1e-4_100k`. Written before the run:
- Return at 100k above 450 (DrQ's best seed): run seeds 2 and 3, a clear win is still possible. At or below 450: stop with this network, because three
  seeds could then no longer show by our rule that it beats DrQ. Below 280 would be a hint that it is worse, not a result.
- The difference to 310 is one seed against one seed. DrQ's own seeds differ by 170, so a smaller difference says nothing about the learning rate.

### Result of `drq_vsimba` with lr 1e-4, 100k steps, seed 1

2026-12-24, 20:44-21:47 (1 h 03 min), exit 0, commit 73598ed. One seed.

| cheetah-run | 50k | 60k | 70k | 80k | 90k | **100k** | mean of the ten evaluations |
|---|---|---|---|---|---|---|---|
| **lr 1e-4** | 117 | 183 | 190 | 96 | 205 | **249** | 108 |
| lr 1e-3 | 209 | 192 | 305 | 315 | 331 | 310 | 178 |
| DrQ, mean of 3 seeds | 197 | 233 | 261 | 310 | 330 | 351 | 185 |

- By the rule: 249 is not above 450, so **stop with this network**. It is also below 280, DrQ's lowest seed: a hint that it is worse, not a result.
- Lower than lr 1e-3 at every evaluation from 40k on, but this is one seed against one seed (difference 61 at 100k, DrQ's own seeds differ by 170).
- **The healthier start did not lead to a higher return.** Avoiding the early Q jump was not what held the network back here. Slower learning with the lower
  rate is a possible reason, not tested.
- Uneven between episodes: at 100k from 50 to 354 (std 107); std 72-107 from 70k on.
- **Correction on speed:** this run did 26 env steps/s, the lr 1e-3 run and the 20k test 13, with the same code. In between the PC was restarted, which removed the
  stuck profiling process. So that process probably halved the speed; "speed was normal" in the entry of the lr 1e-3 run is wrong, and so may be the 0.31 s per
  step measured before it. A V-Simba run costs about 1.1 h, not 2.1 h. The returns are not affected: the first logged values of the 20k and the 100k run are identical.
