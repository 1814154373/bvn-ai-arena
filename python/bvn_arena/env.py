from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import _bvn_core
from .bot_api import FighterBot
from .constants import DEFAULT_OBS_DELAY_FRAMES, NUM_ACTIONS, OBS_DIM, ROSTER, competition_rules, default_data_dir

# Catch stale in-place extensions before the first simulation/official receipt.
if _bvn_core.NUM_ACTIONS != NUM_ACTIONS or _bvn_core.OBS_DIM != OBS_DIM:
    raise ImportError("Native BVN extension has a different action/observation ABI; rebuild or reinstall")


class BvnDualEnv:
    """Two-player symmetric environment directly wrapping the Rust deterministic engine."""

    def __init__(
        self,
        p1_fighter: str = "ichigo",
        p2_fighter: str = "naruto",
        data_dir: str | Path | None = None,
        obs_delay_frames: int = DEFAULT_OBS_DELAY_FRAMES,
        mirror_p2: bool = True,
        record_replay: bool = False,
        seed: int = 0,
        map_id: str | None = None,
    ) -> None:
        self.data_dir = str(Path(data_dir) if data_dir else default_data_dir())
        self.p1_fighter = p1_fighter
        self.p2_fighter = p2_fighter
        self.obs_delay_frames = obs_delay_frames
        self.mirror_p2 = mirror_p2
        self.record_replay = record_replay
        self._core = _bvn_core.PyMatchEngine(
            self.data_dir,
            p1_fighter,
            p2_fighter,
            seed,
            obs_delay_frames,
            mirror_p2,
            record_replay,
            map_id,
        )
        self.map_id: str = self._core.map_id

    def reset(
        self,
        seed: int = 0,
        initial_qi_p1: float | None = None,
        initial_qi_p2: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        o1, o2 = self._core.reset(seed, initial_qi_p1, initial_qi_p2)
        return np.asarray(o1, dtype=np.float32), np.asarray(o2, dtype=np.float32)

    def action_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (mask_p1, mask_p2) bool arrays of shape (21,) derived strictly from self state."""
        m1, m2 = self._core.current_action_masks()
        return np.asarray(m1, dtype=bool), np.asarray(m2, dtype=bool)

    def step(
        self, act_p1: int, act_p2: int
    ) -> tuple[np.ndarray, np.ndarray, float, float, bool, dict[str, Any]]:
        o1, o2, done, winner, dmg1, dmg2, frame = self._core.step(int(act_p1), int(act_p2))
        r1 = (dmg1 - dmg2) / 100.0
        r2 = -r1
        if done:
            if winner == 1:
                r1 += 5.0
                r2 -= 5.0
            elif winner == 2:
                r1 -= 5.0
                r2 += 5.0
        info = {
            "winner": winner,
            "damage_dealt_p1": dmg1,
            "damage_dealt_p2": dmg2,
            "frame": frame,
        }
        return (
            np.asarray(o1, dtype=np.float32),
            np.asarray(o2, dtype=np.float32),
            float(r1),
            float(r2),
            bool(done),
            info,
        )

    def stats(self) -> dict[str, Any]:
        return dict(self._core.stats())

    def export_replay_json(self, p1_bot_name: str = "P1", p2_bot_name: str = "P2") -> str:
        return self._core.export_replay_json(p1_bot_name, p2_bot_name)

    def current_snapshot_json(self) -> str:
        return self._core.current_snapshot_json()

    def map_json(self) -> str:
        return self._core.map_json()


class BvnSingleAgentEnv(gym.Env):
    """Standard Gymnasium Env for training a single RL agent against a FighterBot opponent.

    `info["action_mask"]` provides a zero-leak 21-dim bool mask of currently legal actions.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        fighter_id: str = "ichigo",
        opp_fighter_id: str = "naruto",
        opponent: FighterBot | None = None,
        data_dir: str | Path | None = None,
        obs_delay_frames: int = DEFAULT_OBS_DELAY_FRAMES,
        frame_skip: int = 1,
        reward_fn: Callable[[np.ndarray, float, float, bool, int], float] | None = None,
        seed: int = 0,
        stall_watchdog_frames: int | None = None,
        map_id: str | None = None,
    ) -> None:
        super().__init__()
        if opponent is None:
            from .baselines import create_baseline_bot

            opponent = create_baseline_bot("VERY_HARD")
        self.fighter_id = fighter_id
        self.opp_fighter_id = opp_fighter_id
        self.opponent = opponent
        sig = inspect.signature(opponent.act)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        self._opp_accepts_mask = len(params) >= 2 or any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        self.frame_skip = max(1, int(frame_skip))
        self.reward_fn = reward_fn
        self._stall_watchdog_frames = (
            int(competition_rules(data_dir).get("stall_watchdog_frames", 0))
            if stall_watchdog_frames is None
            else max(0, int(stall_watchdog_frames))
        )
        self._frame = 0
        self._last_damage_frame = 0
        self.dual = BvnDualEnv(
            p1_fighter=fighter_id,
            p2_fighter=opp_fighter_id,
            data_dir=data_dir,
            obs_delay_frames=obs_delay_frames,
            mirror_p2=True,
            record_replay=False,
            seed=seed,
            map_id=map_id,
        )
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self._last_obs_p2 = np.zeros(OBS_DIM, dtype=np.float32)

    def action_mask(self) -> np.ndarray:
        m1, _ = self.dual.action_masks()
        return m1

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        s = int(seed) if seed is not None else int(self.np_random.integers(1, 2**31 - 1))
        o1, o2 = self.dual.reset(seed=s)
        self._last_obs_p2 = o2
        self._frame = 0
        self._last_damage_frame = 0
        self.opponent.reset(self.opp_fighter_id, self.fighter_id, side=1, seed=s)
        m1, _ = self.dual.action_masks()
        return o1, {"action_mask": m1}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        total_reward = 0.0
        total_dmg_p1 = 0.0
        total_dmg_p2 = 0.0
        done = False
        truncated = False
        info: dict[str, Any] = {}
        o1 = np.zeros(OBS_DIM, dtype=np.float32)
        for _ in range(self.frame_skip):
            _, m2 = self.dual.action_masks()
            opp_act = self.opponent.act(self._last_obs_p2, m2) if self._opp_accepts_mask else self.opponent.act(self._last_obs_p2)
            o1, o2, r1, _, done, info = self.dual.step(int(action), int(opp_act))
            self._last_obs_p2 = o2
            self._frame = int(info["frame"])
            if info["damage_dealt_p1"] or info["damage_dealt_p2"]:
                self._last_damage_frame = self._frame
            total_dmg_p1 += info["damage_dealt_p1"]
            total_dmg_p2 += info["damage_dealt_p2"]
            if self.reward_fn is not None:
                total_reward += self.reward_fn(
                    o1, info["damage_dealt_p1"], info["damage_dealt_p2"], done, info["winner"]
                )
            else:
                total_reward += r1
            if done:
                break
            if self._stall_watchdog_frames > 0 and (self._frame - self._last_damage_frame) >= self._stall_watchdog_frames:
                truncated = True
                break
        m1, _ = self.dual.action_masks()
        info["action_mask"] = m1
        info["damage_dealt_p1"] = total_dmg_p1
        info["damage_dealt_p2"] = total_dmg_p2
        if done or truncated:
            info["stats"] = self.dual.stats()
        return o1, float(total_reward), done, truncated, info


class BvnVecEnv:
    """Multi-threaded Rayon vectorized environment running N fighting matches in parallel."""

    def __init__(
        self,
        num_envs: int = 32,
        matchups: list[tuple[str, str]] | None = None,
        data_dir: str | Path | None = None,
        obs_delay_frames: int = DEFAULT_OBS_DELAY_FRAMES,
        mirror_p2: bool = True,
        auto_reset: bool = True,
        base_seed: int = 1,
        map_ids: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.data_dir = str(Path(data_dir) if data_dir else default_data_dir())
        if matchups is None:
            all_pairs = [(a, b) for a in ROSTER for b in ROSTER]
            matchups = [all_pairs[i % len(all_pairs)] for i in range(num_envs)]
            # Rotate the map per complete roster pass. Simple modulo otherwise
            # permanently binds each opponent to one of the two public maps.
            if map_ids:
                map_ids = [map_ids[(i % len(all_pairs) + i // len(all_pairs)) % len(map_ids)]
                           for i in range(num_envs)]
        self.matchups = matchups
        self.num_envs = len(matchups)
        resolved_maps = [str(m) for m in map_ids] if map_ids else None
        self._core = _bvn_core.PyVecMatchEngine(
            self.data_dir,
            matchups,
            base_seed,
            obs_delay_frames,
            mirror_p2,
            auto_reset,
            resolved_maps,
        )
        self.map_ids: list[str] = list(self._core.map_ids)

    def reset_all(self, base_seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
        o1, o2 = self._core.reset_all(base_seed)
        return (
            np.asarray(o1, dtype=np.float32).reshape(self.num_envs, OBS_DIM),
            np.asarray(o2, dtype=np.float32).reshape(self.num_envs, OBS_DIM),
        )

    def action_masks_all(self) -> tuple[np.ndarray, np.ndarray]:
        m1, m2 = self._core.current_action_masks_all()
        return (
            np.asarray(m1, dtype=bool).reshape(self.num_envs, NUM_ACTIONS),
            np.asarray(m2, dtype=bool).reshape(self.num_envs, NUM_ACTIONS),
        )

    def step_batch(
        self, actions_p1: np.ndarray | list[int], actions_p2: np.ndarray | list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a1 = [int(x) for x in actions_p1]
        a2 = [int(x) for x in actions_p2]
        o1, o2, dones, winners, dmg1, dmg2 = self._core.step_batch(a1, a2)
        return (
            np.asarray(o1, dtype=np.float32).reshape(self.num_envs, OBS_DIM),
            np.asarray(o2, dtype=np.float32).reshape(self.num_envs, OBS_DIM),
            np.asarray(dones, dtype=bool),
            np.asarray(winners, dtype=np.int8),
            np.asarray(dmg1, dtype=np.float32),
            np.asarray(dmg2, dtype=np.float32),
        )
