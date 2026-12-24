"""Run the methods x tasks x seeds grid, N jobs at a time, resumable.

  python scripts/run_grid.py                       # full Phase 6 grid into D:/drl2_runs
  python scripts/run_grid.py --dry_run             # list jobs and the time estimate only
  python scripts/run_grid.py --status              # table of done / running / missing runs

Behaviour (IMPLEMENTATION_PLAN sec. 4.11; written in Python instead of PowerShell so the GPU
check, the stall watchdog and the status table are testable and work the same on both machines):
- A run whose final.pt exists is skipped, so the grid can be stopped and restarted at any time.
- A run folder without final.pt (crashed or killed) is renamed to seed<k>.failed-<time> and redone.
- Refuses to start if another python process holds GPU memory (Windows): on this machine stuck
  processes once held 5 GB of VRAM and slowed every run 8x (STUDY_NOTES, Phase 3).
- Watchdog: a run whose train.csv / eval.csv has not changed for --stall_min minutes is killed and
  recorded as failed (it can be rerun by starting the grid again).
- Seed by seed, longest jobs first within a seed (by an estimate of their update count).
- Each job's stdout/stderr goes to <run>/stdout.log; one line per job event goes to
  <out_dir>/grid_log.txt.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["state_sac", "pixel_sac", "drq", "curl"]
TASKS = ["cartpole-swingup", "walker-walk", "cheetah-run"]
# Rough seconds per agent step (update + env), measured on machine A in Phases 2-5.
SEC_PER_UPDATE = {"state_sac": 0.012, "state_sac_norm": 0.013, "pixel_sac": 0.065, "drq": 0.113, "curl": 0.105, "sac_ae": 0.055,
                  "drq_km1": 0.072, "drq_cutout": 0.115, "drq_mlr": 0.31, "drq_vsimba": 0.31, "drq_attn": 0.16,  # drq_attn is a guess until measured
                  "drq_kp": 0.36, "drq_kp_ssl": 0.36, "drq_kp_inv": 0.38, "drq_kp_inv_cov": 0.38}


def action_repeat(task, method=None):
    """The method's own action_repeat if its yaml sets one, else the task's."""
    if method is not None:
        own = (yaml.safe_load(open(ROOT / "configs" / f"{method}.yaml")) or {}).get("action_repeat")
        if own is not None:
            return own
    return yaml.safe_load(open(ROOT / "configs" / "tasks.yaml"))[task]["action_repeat"]


def run_dir(out_dir, method, task, seed):
    return Path(out_dir) / method / task / f"seed{seed}"


def estimate_s(method, task, steps):
    return steps / action_repeat(task, method) * SEC_PER_UPDATE.get(method, 0.1)


def fmt(sec):
    return f"{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m"


def stray_gpu_python():
    """PIDs (and MB) of python processes other than us that hold dedicated GPU memory. Windows only;
    elsewhere returns [] (use nvidia-smi by hand on Linux)."""
    if os.name != "nt":
        return []
    ps = ("$c = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
          "$c.CounterSamples | Where-Object { $_.CookedValue -gt 100MB } | "
          "ForEach-Object { if ($_.InstanceName -match 'pid_(\\d+)_') { \"$($matches[1]) $([int]($_.CookedValue/1MB))\" } }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    mem = {}
    for line in out.strip().splitlines():
        pid, mb = line.split()
        mem[int(pid)] = mem.get(int(pid), 0) + int(mb)
    if not mem:
        return []
    tl = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    names = {}
    for row in tl.strip().splitlines():
        parts = [p.strip('"') for p in row.split('","')]
        if len(parts) > 1 and parts[1].isdigit():
            names[int(parts[1])] = parts[0].lower()
    return [(pid, mb) for pid, mb in mem.items()
            if names.get(pid, "").startswith("python") and pid != os.getpid()]


def log(out_dir, msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(Path(out_dir) / "grid_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def last_change(d):
    times = [p.stat().st_mtime for p in (d / "train.csv", d / "eval.csv", d / "stdout.log") if p.exists()]
    return max(times) if times else None


def status(args, jobs):
    rows = []
    for m, t, s in jobs:
        d = run_dir(args.out_dir, m, t, s)
        if (d / "final.pt").exists():
            ev = (d / "eval.csv").read_text().strip().splitlines()
            st = f"done   {float(ev[-1].split(',')[1]):7.1f}"
        elif (d / "train.csv").exists():
            tr = (d / "train.csv").read_text().strip().splitlines()
            step = tr[-1].split(",")[0] if len(tr) > 1 else "0"
            st = f"partial @ {step}"
        else:
            st = "missing"
        rows.append(f"{m:10s} {t:17s} seed{s}  {st}")
    print("\n".join(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=100_000)
    # Default 1: on machine A two parallel jobs gave only ~8% more throughput, and with the desktop's
    # own VRAM use they filled the 16 GB card and spilled into shared memory (each run ~10x slower,
    # 2026-12-13). Use 2 only on a GPU with spare memory.
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--out_dir", default="D:/drl2_runs")
    p.add_argument("--stall_min", type=float, default=20)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--ignore_gpu_check", action="store_true")
    args = p.parse_args()

    all_jobs = [(m, t, s) for m in args.methods for t in args.tasks for s in args.seeds]
    if args.status:
        return status(args, all_jobs)
    jobs = [j for j in all_jobs if not (run_dir(args.out_dir, *j) / "final.pt").exists()]
    # Seed by seed, longest first within a seed: a complete seed-1 picture early (finds problems
    # on walker / cheetah before all seeds are spent), while keeping the parallel slots busy.
    jobs.sort(key=lambda j: (j[2], -estimate_s(j[0], j[1], args.steps)))
    total = sum(estimate_s(m, t, args.steps) for m, t, _ in jobs)
    print(f"{len(all_jobs) - len(jobs)} of {len(all_jobs)} runs already done; {len(jobs)} to run, "
          f"~{fmt(total)} of GPU time (parallel slots give little speed-up on one GPU).")
    if args.dry_run:
        for j in jobs:
            print(f"  {j[0]:10s} {j[1]:17s} seed{j[2]}  ~{fmt(estimate_s(j[0], j[1], args.steps))}")
        return
    if not jobs:
        return

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    stray = stray_gpu_python()
    if stray and not args.ignore_gpu_check:
        sys.exit(f"Refusing to start: python processes hold GPU memory {stray} (pid, MB). "
                 f"Close them (Task Manager) or pass --ignore_gpu_check.")

    log(args.out_dir, f"grid start: {len(jobs)} jobs, parallel {args.parallel}, est. {fmt(total)}")
    running = {}  # Popen -> (job, dir, start time, log file)
    queue = list(jobs)
    failed = []
    while queue or running:
        while queue and len(running) < args.parallel:
            m, t, s = queue.pop(0)
            d = run_dir(args.out_dir, m, t, s)
            if d.exists():  # partial run from a crash or a kill: keep it aside, start clean
                d.rename(d.with_name(f"{d.name}.failed-{dt.datetime.now():%Y%m%d-%H%M%S}"))
            d.mkdir(parents=True)
            lf = open(d / "stdout.log", "w", encoding="utf-8")
            cmd = [sys.executable, str(ROOT / "train.py"), "--method", m, "--task", t, "--seed", str(s),
                   "--steps", str(args.steps), "--out_dir", args.out_dir]
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
            running[proc] = ((m, t, s), d, time.time(), lf)
            log(args.out_dir, f"start  {m} {t} seed{s}  pid {proc.pid}")
        time.sleep(15)
        for proc in list(running):
            (m, t, s), d, t0, lf = running[proc]
            code = proc.poll()
            changed = last_change(d) or t0
            if code is None and time.time() - changed > args.stall_min * 60:
                proc.kill()
                code = "stalled"
            if code is None:
                continue
            lf.close()
            del running[proc]
            ok = code == 0 and (d / "final.pt").exists()
            if not ok:
                failed.append((m, t, s))
            log(args.out_dir, f"{'done ' if ok else 'FAIL '} {m} {t} seed{s}  exit {code}  {fmt(time.time() - t0)}")
    log(args.out_dir, f"grid end: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed}")


if __name__ == "__main__":
    main()
