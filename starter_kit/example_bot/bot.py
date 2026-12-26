from __future__ import annotations

import numpy as np

from bvn_arena import Action, FighterBot, OBS_INDEX


class ExampleStarterBot(FighterBot):
    """Minimal valid FighterBot submission template for AI Agents to build upon."""

    name = "ExampleStarterBot"
    track = "open"

    def __init__(self) -> None:
        self._step = 0

    def reset(
        self,
        fighter_id: str,
        opp_fighter_id: str,
        side: int,
        seed: int = 0,
    ) -> None:
        self._step = 0

    def act(self, obs: np.ndarray) -> int:
        self._step += 1
        rel_dx = float(obs[OBS_INDEX["rel_dx"]]) * 1200.0
        facing = float(obs[OBS_INDEX["self_facing"]])
        if obs[OBS_INDEX["self_can_escape"]] > 0.5:
            return int(Action.ESCAPE)
        if (rel_dx > 15 and facing < 0) or (rel_dx < -15 and facing > 0):
            return int(Action.MOVE_RIGHT if rel_dx > 0 else Action.MOVE_LEFT)
        if abs(rel_dx) > 120.0:
            return int(Action.RANGED if self._step % 25 == 0 else (Action.MOVE_RIGHT if rel_dx > 0 else Action.MOVE_LEFT))
        return int(Action.ATTACK)


def create_bot() -> FighterBot:
    return ExampleStarterBot()
