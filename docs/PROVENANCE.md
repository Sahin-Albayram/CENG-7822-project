# Provenance

Course rule: mark which code the students wrote and which came from elsewhere.

No code is copied from the reference implementations (DrQ, CURL, SAC-AE). Their papers and
appendix tables are read for hyper-parameters only; each value's source is noted in `configs/`.

| File | Origin | Notes |
| --- | --- | --- |
| `docs/IMPLEMENTATION_PLAN.md` | written by AI agent with students | spec for the build |
| `docs/STUDY_NOTES.md` | written by AI agent | answers to each phase's "Explain" questions |
| `README.md` | written by AI agent | |
| `requirements.txt` | written by AI agent | |
| `.gitignore`, `pytest.ini` | written by AI agent | |
| `configs/*.yaml` | written by AI agent | values from the cited papers, not yet all verified (Phase 3) |
| `drl2/config.py` | written by AI agent | config loading, run metadata |
| `drl2/utils.py` | written by AI agent | seeding, soft update, timer |
| `drl2/logger.py` | written by AI agent | CSV logger |
| `drl2/envs.py` | written by AI agent | DMC wrappers; uses `dm_control` (external library) |
| `drl2/buffer.py` | written by AI agent | single-frame pixel replay buffer |
| `drl2/fastconv.py` | written by AI agent | conv weight gradient via unfold + bmm (ROCm speed workaround) |
| `drl2/networks.py` | written by AI agent | MLP, conv encoder, self-attention encoder (Phase 10), tanh-Gaussian actor, twin-Q critic |
| `drl2/sac.py` | written by AI agent | SAC v2 losses, temperature, target updates |
| `drl2/drq.py` | written by AI agent | DrQ update: K-view target average, M-view critic loss |
| `drl2/curl.py` | written by AI agent | CURL: bilinear InfoNCE head, momentum key encoder, 100->84 crops |
| `drl2/sac_ae.py` | written by AI agent | SAC-AE: decoder, 5-bit target, latent penalty, AE optimisers |
| `configs/drq_km1.yaml`, `configs/drq_attn.yaml` | written by AI agent | Phase 10 ablation (K=M=1) and self-attention extension configs |
| `configs/drq_cutout.yaml`, `random_cutout` in `drl2/augment.py` | written by AI agent | DrQ + partial masking (cutout); trying it was the student's suggestion |
| `drl2/drq_mlr.py`, `configs/drq_mlr.yaml`, `sample_sequences` in `drl2/buffer.py`, `tests/test_drq_mlr.py` | written by AI agent | DrQ + masking prediction; method of MLR (Yu et al. 2022, arXiv:2201.12096), re-implemented from the paper; details the paper leaves open were read in the authors' public code, not copied |
| `drl2/drq_vsimba.py`, `configs/drq_vsimba.yaml`, `tests/test_drq_vsimba.py` | written by AI agent | DrQ with the network of V-Simba (Kim et al. 2026, arXiv:2608.07870), re-implemented from the paper; details it leaves open were read in the authors' public code, not copied |
| `drl2/drq_kp.py`, `configs/drq_kp.yaml`, `configs/drq_kp_ssl.yaml`, `configs/drq_kp_inv.yaml`, `configs/drq_kp_inv_cov.yaml` | written by AI agent | keypoint extension; the idea (find the important parts, use their position and past, then build features) is the students' |
| `analysis/keypoint_view.py` | written by AI agent | keypoints drawn on frames, share of keypoints on the body |
| `analysis/heatmap_view.py` | written by AI agent | softmax heatmaps of the keypoint encoder, share of heat on the body |
| `analysis/mask_check.py` | written by AI agent | do the features survive when half of the image is hidden? (DrQ, cutout, masking prediction) |
| `analysis/inverse_check.py` | written by AI agent | does the action predictor of `drq_kp_inv` use the motion, or guess the policy? |
| `analysis/variant_figures.py` | written by AI agent | figures about the variants: State SAC settings, keypoints, augmentations, V-Simba diagram and learning rate |
| `analysis/variants_plot.py` | written by AI agent | cheetah curves of Pixel SAC, DrQ and all DrQ variants we tried |
| `analysis/shift_check.py` | written by AI agent | how much a small image shift changes the value of each trained critic |
| `analysis/spread_check.py` | written by AI agent | can joint angles and velocities be read better with the covariance / peak height of the heatmaps? |
| `configs/state_sac_norm.yaml` | written by AI agent | State SAC with normalised inputs (diagnostic) |
| `scripts/run_phase8_10.ps1` | written by AI agent | queue for the Phase 8 / 10 runs |
| `drl2/evaluate.py` | written by AI agent | deterministic eval, 256x256 video with return overlay |
| `train.py` | written by AI agent | training loop |
| `drl2/augment.py` | written by AI agent | DrQ random shift, CURL crops |
| `tests/*.py` | written by AI agent | |
| `scripts/smoke_test.py` | written by AI agent | Phase 0 environment check |
| `scripts/benchmark.py` | written by AI agent | Phase 1 speed / RAM benchmark |
| `scripts/run_grid.py` | written by AI agent | Phase 6 grid launcher (resumable, GPU check, watchdog) |
| `analysis/common.py` | written by AI agent | run discovery, published scores, agent loading, frame grids |
| `analysis/plots.py` | written by AI agent | learning curves with bootstrap CI bands |
| `analysis/aggregate.py` | written by AI agent | 100k tables, IQM + stratified bootstrap, gap closed |
| `analysis/compare_video.py` | written by AI agent | side-by-side method video + still grid |
| `analysis/progress_montage.py` | written by AI agent | checkpoint montage video + still grid |
| `analysis/agent_view.py` | written by AI agent | frame stack, DrQ shifts, CURL crops figure |
| `docs/CODE_GUIDE.md` | written by AI agent | what each part of the code does, with the RL theory |
| `docs/DIARY.md` | written by AI agent | incident diary (State SAC action repeat) |
