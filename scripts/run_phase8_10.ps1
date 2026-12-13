# Queue for Phases 8 and 10 (written by AI agent, see docs/PROVENANCE.md).
# Waits for the running 100k grid (pass its PID), then:
#   1. gate runs on cartpole-swingup, seed 1: SAC-AE (Phase 8) and DrQ + self-attention (Phase 10)
#   2. the full 3 tasks x 3 seeds grid for sac_ae, drq_attn and the drq_km1 ablation.
# run_grid.py skips finished runs, so this script can be restarted at any time.
param([int]$WaitPid = 0, [string]$OutDir = "D:/drl2_runs")
$py = "D:\envs\drl2\python.exe"
Set-Location (Split-Path $PSScriptRoot -Parent)
if ($WaitPid -gt 0) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
& $py scripts\run_grid.py --methods sac_ae drq_attn --tasks cartpole-swingup --seeds 1 --out_dir $OutDir
& $py scripts\run_grid.py --methods sac_ae drq_attn drq_km1 --out_dir $OutDir
