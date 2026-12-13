"""Config loading: base.yaml <- <method>.yaml <- tasks.yaml action repeat <- CLI overrides.

Later sources win. The result is a plain dict. `dump_config` writes the fully resolved dict
plus run metadata (git commit, library versions, machine, GPU) so every run is reproducible
and runs from the two machines can be told apart.

Written by AI agent (see docs/PROVENANCE.md).
"""

import platform
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_override(text):
    """'key=value' -> (key, value), with value parsed as YAML (so 1e-3, true, null work)."""
    if "=" not in text:
        raise ValueError(f"override must look like key=value, got {text!r}")
    key, raw = text.split("=", 1)
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:  # YAML 1.1 reads "3e-4" as a string; accept it as a number
            value = float(value)
        except ValueError:
            pass
    return key.strip(), value


def load_config(method, overrides=None):
    """Return the resolved config dict for `method`.

    `overrides` is a dict (e.g. from argparse) or a list of 'key=value' strings. Unknown keys are
    an error, so a typo on the command line cannot silently do nothing.
    """
    cfg = _read_yaml(CONFIG_DIR / "base.yaml")
    method_file = CONFIG_DIR / f"{method}.yaml"
    if not method_file.exists():
        known = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem not in ("base", "tasks"))
        raise ValueError(f"unknown method {method!r}; known: {known}")
    cfg.update(_read_yaml(method_file))
    cfg["method"] = method

    overrides = overrides or {}
    if isinstance(overrides, (list, tuple)):
        overrides = dict(parse_override(o) for o in overrides)
    for key, value in overrides.items():
        if key not in cfg:
            raise KeyError(f"unknown config key {key!r}")
        cfg[key] = value

    # Per-task values from the method yaml (e.g. CURL's lr on cheetah). Command-line overrides win.
    for key, value in (cfg.get("task_overrides") or {}).get(cfg["task"], {}).items():
        if key not in cfg:
            raise KeyError(f"task_overrides: unknown config key {key!r}")
        if key not in overrides:
            cfg[key] = value

    # Action repeat comes from the task unless set explicitly.
    if cfg.get("action_repeat") is None:
        tasks = _read_yaml(CONFIG_DIR / "tasks.yaml")
        if cfg["task"] not in tasks:
            raise ValueError(f"task {cfg['task']!r} missing from tasks.yaml")
        cfg["action_repeat"] = tasks[cfg["task"]]["action_repeat"]
    return cfg


def run_metadata():
    """Facts about the code and machine that produced a run."""
    meta = {"hostname": platform.node(), "os": platform.platform(), "python": platform.python_version()}
    try:
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["git_dirty"] = bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        meta["git_commit"] = "unknown"
    try:
        import torch

        meta["torch"] = str(torch.__version__)  # TorchVersion is a str subclass yaml rejects
        meta["backend"] = "rocm" if torch.version.hip else ("cuda" if torch.version.cuda else "cpu")
        meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except ImportError:
        pass
    for mod in ("dm_control", "mujoco", "numpy"):
        try:
            meta[mod] = str(__import__(mod).__version__)
        except (ImportError, AttributeError):
            meta[mod] = "unknown"
    return meta


def dump_config(cfg, path):
    """Write the resolved config and run metadata to `path` (YAML)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "_meta": run_metadata()}, f, sort_keys=False)
