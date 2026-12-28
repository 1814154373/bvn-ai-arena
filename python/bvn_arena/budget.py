from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import _bvn_core
from .constants import (
    NUM_ACTIONS,
    DEFAULT_OBS_DELAY_FRAMES,
    PUBLIC_MAPS,
    DEFAULT_MAP_ID,
    ROSTER,
    competition_rules,
    default_data_dir,
)
from .env import BvnVecEnv


class TrainingBudgetExhausted(RuntimeError):
    """The caller-selected stopping condition has been reached."""


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ruleset_fingerprint(data_dir: str | Path | None = None) -> str:
    """Hash rules, canonical public maps (excluding hidden competition reveal maps), and fighters."""
    d = Path(data_dir) if data_dir else default_data_dir()
    h = hashlib.sha256()
    map_paths = [d / "maps" / "standard_arena.json"] + [
        d / "maps" / f"{mid}.json"
        for mid in PUBLIC_MAPS
        if (d / "maps" / f"{mid}.json").is_file()
    ]
    paths = [d / "rules" / "sports_v1.json"] + map_paths + [
        d / "fighters" / f"{fid}.json" for fid in ROSTER
    ]
    h.update(_bvn_core.KERNEL_SHA256.encode("ascii"))
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(json.dumps(json.loads(p.read_text(encoding="utf-8-sig")), sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode("utf-8"))
    return h.hexdigest()


def verify_training_receipt(
    bot_spec: str,
    *,
    max_env_steps: int | None = None,
    max_wall_sec: float | None = None,
    expected_obs_delay: int = DEFAULT_OBS_DELAY_FRAMES,
    data_dir: str | Path | None = None,
    wall_grace_sec: float = 2.0,
) -> dict[str, Any]:
    """Check model, engine and receipt identity. Optional caller limits are for local experiments."""
    if max_wall_sec is not None and (
        isinstance(max_wall_sec, bool)
        or not isinstance(max_wall_sec, (int, float))
        or not math.isfinite(max_wall_sec)
        or max_wall_sec <= 0
    ):
        raise ValueError("max_wall_sec must be positive and finite")
    if (
        isinstance(wall_grace_sec, bool)
        or not isinstance(wall_grace_sec, (int, float))
        or not math.isfinite(wall_grace_sec)
        or wall_grace_sec < 0
    ):
        raise ValueError("wall_grace_sec must be nonnegative and finite")
    if bot_spec.startswith("builtin:"):
        raise ValueError(f"Built-in bot '{bot_spec}' cannot supply a pure_rl training receipt")

    p = Path(bot_spec)
    if p.is_dir():
        sub_dir = p
        manifest_path = sub_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Missing manifest.json in pure_rl submission '{sub_dir}'")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupted manifest.json in '{sub_dir}': {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("type") != "onnx" or not isinstance(manifest.get("model_path"), str) or not manifest.get("model_path"):
            raise ValueError(f"manifest.json in '{sub_dir}' must declare type='onnx' and model_path")
        model_path = (sub_dir / manifest["model_path"]).resolve()
        if not model_path.is_relative_to(sub_dir.resolve()):
            raise ValueError("Model must reside in its submission directory")
    elif p.suffix == ".onnx" and p.is_file():
        sub_dir = p.parent
        model_path = p
    else:
        raise ValueError(f"pure_rl submission '{bot_spec}' must be an ONNX directory or .onnx file")

    if not model_path.is_file():
        raise ValueError(f"Missing ONNX model file '{model_path}'")

    receipt_path = sub_dir / "training_receipt.json"
    if not receipt_path.is_file():
        raise ValueError(
            f"Missing required training_receipt.json in '{sub_dir}'. "
            "Pure-RL entrants must train with BudgetedVecEnv and submit training_receipt.json."
        )

    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted training_receipt.json in '{sub_dir}': {exc}") from exc

    if not isinstance(receipt, dict):
        raise ValueError("Training receipt must be a JSON object")
    if receipt.get("receipt_version") != "bvn_training_receipt_v2":
        raise ValueError(
            f"Historical or invalid receipt_version={receipt.get('receipt_version')!r} in '{receipt_path}'"
        )

    steps = receipt.get("total_env_steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ValueError(f"Invalid total_env_steps={steps!r} in '{receipt_path}'")
    # These invariants come from BudgetedVecEnv, independently of algorithm
    # choice and without imposing a competition-wide training budget.
    if receipt.get("ruleset_id") != competition_rules(data_dir)["ruleset_id"]:
        raise ValueError("Training ruleset_id mismatch")
    if type(receipt.get("num_actions")) is not int or receipt["num_actions"] != NUM_ACTIONS:
        raise ValueError(f"Training receipt action space mismatch: expected {NUM_ACTIONS}")
    seed, width = receipt.get("seed"), receipt.get("num_envs")
    if type(seed) is not int or seed < 0 or type(width) is not int or width <= 0 or steps % width:
        raise ValueError("Inconsistent seed, num_envs or total_env_steps in training receipt")
    maps = receipt.get("maps")
    if (not isinstance(maps, list) or not maps or len(maps) > width
            or any(mid not in (*PUBLIC_MAPS, DEFAULT_MAP_ID) for mid in maps)
            or len(set(maps)) != len(maps)):
        raise ValueError("Invalid or non-public training maps in receipt")
    counts = [receipt.get(k) for k in ("total_episodes", "p1_wins", "p2_wins", "draws")]
    if (any(type(n) is not int or n < 0 for n in counts)
            or counts[0] != sum(counts[1:]) or counts[0] > steps):
        raise ValueError("Inconsistent training episode counts")
    if max_env_steps is not None and steps > max_env_steps:
        raise ValueError(
            f"Training step budget exceeded: {steps:,} > allowed {max_env_steps:,} ({receipt_path})"
        )

    wall = receipt.get("wall_seconds")
    if (
        not isinstance(wall, (int, float))
        or isinstance(wall, bool)
        or (isinstance(wall, float) and not math.isfinite(wall))
        or wall < 0
    ):
        raise ValueError(f"Invalid wall_seconds={wall!r} in '{receipt_path}'")
    if max_wall_sec is not None and wall > max_wall_sec + wall_grace_sec:
        raise ValueError(
            f"Training wall-time budget exceeded: {wall}s > allowed {max_wall_sec:.1f}s ({receipt_path})"
        )

    expected_fp = compute_ruleset_fingerprint(data_dir)
    actual_fp = receipt.get("ruleset_fingerprint")
    if actual_fp != expected_fp:
        raise ValueError(
            f"Ruleset fingerprint mismatch in '{receipt_path}': "
            f"got {actual_fp!r}, expected {expected_fp!r}"
        )

    obs_delay = receipt.get("obs_delay_frames")
    if obs_delay != expected_obs_delay:
        raise ValueError(
            f"Observation delay mismatch in '{receipt_path}': "
            f"got {obs_delay!r}, expected {expected_obs_delay}"
        )

    recorded_sha = receipt.get("model_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        raise ValueError(
            f"Missing or malformed model_sha256 in '{receipt_path}' (must bind receipt to policy.onnx)"
        )
    actual_sha = compute_file_sha256(model_path)
    if recorded_sha.lower() != actual_sha.lower():
        raise ValueError(
            f"Model SHA-256 mismatch in '{sub_dir}': receipt has {recorded_sha[:12]}..., "
            f"but '{model_path.name}' hashes to {actual_sha[:12]}..."
        )

    if receipt.get("kernel_sha256") != _bvn_core.KERNEL_SHA256:
        raise ValueError("Native kernel fingerprint mismatch")
    meta = receipt.get("meta", {})
    if isinstance(meta, dict) and str(meta.get("algorithm", "")).startswith("Masked-PPO"):
        updates = meta.get("completed_updates")
        if type(updates) is not int or updates <= 0 or meta.get("policy_changed") is not True:
            raise ValueError("Official PPO has no completed policy update")
    return receipt


class BudgetedVecEnv:
    """Record vectorized training; optional caller-selected stopping conditions apply only to that run."""

    def __init__(
        self,
        num_envs: int = 32,
        max_env_steps: int | None = None,
        max_wall_sec: float | None = None,
        matchups: list[tuple[str, str]] | None = None,
        data_dir: str | Path | None = None,
        obs_delay_frames: int = DEFAULT_OBS_DELAY_FRAMES,
        base_seed: int = 1,
        log_interval_steps: int = 100_000,
        map_ids: list[str] | tuple[str, ...] | None = None,
        *,
        defer_wall_clock: bool = False,
    ) -> None:
        if max_env_steps is not None and (type(max_env_steps) is not int or max_env_steps <= 0):
            raise ValueError("max_env_steps must be a positive integer")
        if max_wall_sec is not None and (
            isinstance(max_wall_sec, bool)
            or not isinstance(max_wall_sec, (int, float))
            or not math.isfinite(max_wall_sec)
            or max_wall_sec <= 0
        ):
            raise ValueError("max_wall_sec must be positive and finite")
        # Default training pool uses the 2 official public maps when present in data_dir.
        if map_ids is None:
            d = Path(data_dir) if data_dir else default_data_dir()
            avail = [mid for mid in PUBLIC_MAPS if (d / "maps" / f"{mid}.json").is_file()]
            resolved_maps = avail if avail else None
        else:
            resolved_maps = [str(m) for m in map_ids]
        if resolved_maps and any(mid not in (*PUBLIC_MAPS, DEFAULT_MAP_ID) for mid in resolved_maps):
            raise ValueError("Budgeted training requires public maps or standard_arena")
        self.vec = BvnVecEnv(
            num_envs=num_envs,
            matchups=matchups,
            data_dir=data_dir,
            obs_delay_frames=obs_delay_frames,
            mirror_p2=True,
            auto_reset=True,
            base_seed=base_seed,
            map_ids=resolved_maps,
        )
        self.max_env_steps = max_env_steps
        self.max_wall_sec = max_wall_sec
        self.base_seed = int(base_seed)
        self.obs_delay_frames = int(obs_delay_frames)
        self.ruleset_id = competition_rules(data_dir)["ruleset_id"]
        self.ruleset_fingerprint = compute_ruleset_fingerprint(data_dir)
        self.log_interval_steps = max(1, int(log_interval_steps))

        self.start_time = None if defer_wall_clock else time.perf_counter()
        self._frozen_wall_sec: float | None = None
        self.total_env_steps = 0
        self.total_episodes = 0
        self.p1_wins = 0
        self.p2_wins = 0
        self.draws = 0
        self._window_ep = 0
        self._window_p1_wins = 0
        self._next_log_step = self.log_interval_steps
        self.curve: list[dict[str, Any]] = []

    @property
    def num_envs(self) -> int:
        return self.vec.num_envs

    @property
    def matchups(self) -> list[tuple[str, str]]:
        return self.vec.matchups

    @property
    def map_ids(self) -> list[str]:
        return self.vec.map_ids

    def begin_training(self) -> None:
        """Start a deferred active-training clock once; an active or closed clock cannot reset."""
        if self._frozen_wall_sec is not None:
            raise TrainingBudgetExhausted("Training already finalized")
        if self.start_time is None:
            self.start_time = time.perf_counter()

    @property
    def wall_seconds(self) -> float:
        if self._frozen_wall_sec is not None:
            return self._frozen_wall_sec
        return 0.0 if self.start_time is None else time.perf_counter() - self.start_time

    def freeze_clock(self) -> float:
        """End training permanently before export. Repeated calls return the same elapsed time."""
        if self._frozen_wall_sec is None:
            self._frozen_wall_sec = self.wall_seconds
        return self._frozen_wall_sec

    @property
    def remaining_steps(self) -> float | int:
        if self._frozen_wall_sec is not None:
            return 0
        return math.inf if self.max_env_steps is None else max(0, self.max_env_steps - self.total_env_steps)

    @property
    def budget_exhausted(self) -> bool:
        return self.remaining_steps < self.num_envs or (self.max_wall_sec is not None and self.wall_seconds >= self.max_wall_sec)

    def reset_all(self, base_seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        s = self.base_seed if base_seed is None else int(base_seed)
        return self.vec.reset_all(base_seed=s)

    def action_masks_all(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vec.action_masks_all()

    def step_batch(
        self, actions_p1: np.ndarray | list[int], actions_p2: np.ndarray | list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._frozen_wall_sec is not None:
            raise TrainingBudgetExhausted("Training already finalized")
        if self.max_env_steps is not None and self.total_env_steps + self.num_envs > self.max_env_steps:
            self.freeze_clock()
            raise TrainingBudgetExhausted(
                f"Step budget exceeded: {self.total_env_steps} + {self.num_envs} > {self.max_env_steps}"
            )
        self.begin_training()  # direct callers cannot take a free step on a deferred clock
        elapsed = self.wall_seconds
        if self.max_wall_sec is not None and elapsed >= self.max_wall_sec:
            self.freeze_clock()
            raise TrainingBudgetExhausted(
                f"Wall-time budget exceeded: {elapsed:.2f}s >= {self.max_wall_sec:.2f}s"
            )

        o1, o2, dones, winners, dmg1, dmg2 = self.vec.step_batch(actions_p1, actions_p2)
        self.total_env_steps += self.num_envs

        done_cnt = int(np.sum(dones))
        if done_cnt > 0:
            w1 = int(np.sum(dones & (winners == 1)))
            w2 = int(np.sum(dones & (winners == 2)))
            dr = done_cnt - w1 - w2
            self.total_episodes += done_cnt
            self.p1_wins += w1
            self.p2_wins += w2
            self.draws += dr
            self._window_ep += done_cnt
            self._window_p1_wins += w1

        if self.total_env_steps >= self._next_log_step:
            self.curve.append(
                {
                    "env_steps": self.total_env_steps,
                    "wall_sec": round(self.wall_seconds, 2),
                    "episodes": self._window_ep,
                    "p1_win_rate": round(
                        self._window_p1_wins / max(1, self._window_ep) * 100.0, 2
                    ),
                }
            )
            self._window_ep = 0
            self._window_p1_wins = 0
            self._next_log_step += self.log_interval_steps

        return o1, o2, dones, winners, dmg1, dmg2

    def build_receipt(
        self,
        bot_name: str,
        model_path: str | Path | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Take a progress snapshot without stopping the training clock."""
        wall = self.wall_seconds
        payload: dict[str, Any] = {
            "receipt_version": "bvn_training_receipt_v2",
            "bot_name": bot_name,
            "ruleset_id": self.ruleset_id,
            "num_actions": NUM_ACTIONS,
            "kernel_sha256": _bvn_core.KERNEL_SHA256,
            "ruleset_fingerprint": self.ruleset_fingerprint,
            "obs_delay_frames": self.obs_delay_frames,
            "seed": self.base_seed,
            "num_envs": self.num_envs,
            "maps": sorted(set(self.map_ids)),
            "max_env_steps": self.max_env_steps,
            "max_wall_sec": self.max_wall_sec,
            "total_env_steps": self.total_env_steps,
            "wall_seconds": round(wall, 2),
            "total_episodes": self.total_episodes,
            "p1_wins": self.p1_wins,
            "p2_wins": self.p2_wins,
            "draws": self.draws,
            "curve": [point.copy() for point in self.curve],
        }
        if model_path is not None and Path(model_path).is_file():
            payload["model_file"] = Path(model_path).name
            payload["model_sha256"] = compute_file_sha256(model_path)
        if extra_meta:
            payload["meta"] = extra_meta
        return payload

    def save_receipt(
        self,
        out_dir: str | Path,
        bot_name: str,
        model_path: str | Path | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Finalize training and write the receipt. Use build_receipt for progress snapshots."""
        self.freeze_clock()
        p = Path(out_dir) / "training_receipt.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                self.build_receipt(bot_name, model_path=model_path, extra_meta=extra_meta),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return p
