from __future__ import annotations

import os
import subprocess

from .experiments import StageSpec
from .paths import repo_root, training_root


RUNNER_ENTRYPOINTS = {
    "train_synth": "trainSynth.py",
    "train": "train.py",
    "eval": "eval.py",
}


def list_runners() -> list[str]:
    return sorted(RUNNER_ENTRYPOINTS)


def run_stage(stage: StageSpec, python_bin: str, dry_run: bool = False) -> subprocess.CompletedProcess[str] | None:
    try:
        entrypoint = RUNNER_ENTRYPOINTS[stage.runner]
    except KeyError as exc:
        known = ", ".join(list_runners())
        raise ValueError(f"Unknown runner '{stage.runner}'. Known runners: {known}") from exc

    root = training_root()
    project_root = repo_root()
    env = os.environ.copy()
    pythonpath_parts = [str(project_root), str(root / "src")]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)
    if stage.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = stage.cuda_visible_devices

    cmd = [python_bin, entrypoint, f"--yaml={stage.config}"]
    if dry_run:
        print(f"[dry-run] {' '.join(cmd)}")
        return None

    return subprocess.run(cmd, cwd=root, env=env, check=True, text=True)
