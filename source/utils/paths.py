from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    checkpoints_dir: Path
    artifacts_dir: Path
    log_file: Path
    config_file: Path


def make_run_paths(root: Union[str, Path] = "runs", run_id: Optional[str] = None) -> RunPaths:
    root = Path(root)
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = root / run_id
    checkpoints_dir = run_dir / "checkpoints"
    artifacts_dir = run_dir / "artifacts"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_dir=run_dir,
        checkpoints_dir=checkpoints_dir,
        artifacts_dir=artifacts_dir,
        log_file=run_dir / "train.log",
        config_file=run_dir / "config.json",
    )

