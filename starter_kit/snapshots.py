"""Reusable training evolution snapshot helper for BVN AI Arena (pure_rl).

Usage inside any PyTorch training loop:
    snap = SnapshotManager(out_dir="results/train_run/snapshots", bot_name="strong_rl")
    ...
    if snap.should_save(env_steps=env.total_env_steps, wall_sec=env.wall_seconds):
        snap.save_onnx(onnx_export_fn, env_steps=env.total_env_steps, wall_sec=env.wall_seconds)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable


class SnapshotManager:
    """Exports self-contained ONNX snapshots at regular wall-clock or env-step intervals."""

    def __init__(
        self,
        out_dir: str | Path,
        bot_name: str,
        *,
        every_seconds: float | None = 900.0,  # 15 minutes default (meow-ai-arena style)
        every_steps: int | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.bot_name = bot_name
        self.every_seconds = every_seconds
        self.every_steps = every_steps
        self._last_saved_sec = 0.0
        self._last_saved_steps = 0
        self._count = 0

    def should_save(self, *, env_steps: int, wall_sec: float) -> bool:
        if self.every_seconds is not None and wall_sec - self._last_saved_sec >= self.every_seconds:
            return True
        if self.every_steps is not None and env_steps - self._last_saved_steps >= self.every_steps:
            return True
        return False

    def save_onnx(
        self,
        export_fn: Callable[[Path, str], Any],
        *,
        env_steps: int,
        wall_sec: float,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Invoke `export_fn(snap_dir, snap_name)` to write policy.onnx + manifest.json,
        and record snapshot_meta.json for `bvn-arena eval-snapshots`.
        """
        self._count += 1
        mins = int(wall_sec // 60)
        label = f"snap_{self._count:02d}_{mins:03d}m_{env_steps // 1000:05d}k"
        snap_dir = self.out_dir / label
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_name = f"{self.bot_name}@{mins:03d}m"
        export_fn(snap_dir, snap_name)
        meta = {
            "snapshot": label,
            "bot_name": snap_name,
            "env_steps": int(env_steps),
            "wall_sec": round(float(wall_sec), 2),
            "saved_at_unix": round(time.time(), 2),
        }
        if extra:
            meta.update(extra)
        (snap_dir / "snapshot_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self._last_saved_sec = wall_sec
        self._last_saved_steps = env_steps
        return snap_dir
