from __future__ import annotations

import numpy as np

from .bot_api import FighterBot
from .constants import Action, NUM_ACTIONS, OBS_INDEX


class L0DummyBot(FighterBot):
    """L0 sparring dummy: stands still for combo / basic reward sanity checks."""

    name = "L0_Dummy"
    track = "open"

    def act(self, obs: np.ndarray) -> int:
        return int(Action.NOOP)


class L1RandomBot(FighterBot):
    """L1 sparring bot: weighted random actions."""

    name = "L1_Random"
    track = "open"

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def reset(self, fighter_id: str, opp_fighter_id: str, side: int, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed + side * 7919 + 17)

    def act(self, obs: np.ndarray) -> int:
        return int(self._rng.integers(0, NUM_ACTIONS))


class L1SpamAttackBot(FighterBot):
    """Degenerate sanity-check baseline: faces opponent, closes gap, and spams ATTACK."""

    name = "L1_SpamAttack"
    track = "open"

    def act(self, obs: np.ndarray) -> int:
        rel_dx = float(obs[OBS_INDEX["rel_dx"]]) * 1200.0
        facing = float(obs[OBS_INDEX["self_facing"]])
        if (rel_dx > 18.0 and facing < 0) or (rel_dx < -18.0 and facing > 0):
            return int(Action.MOVE_RIGHT if rel_dx > 0 else Action.MOVE_LEFT)
        if abs(rel_dx) > 95.0:
            return int(Action.MOVE_RIGHT if rel_dx > 0 else Action.MOVE_LEFT)
        return int(Action.ATTACK)


class L1SpamRangedBot(FighterBot):
    """Degenerate sanity-check baseline: faces opponent and spams RANGED projectiles."""

    name = "L1_SpamRanged"
    track = "open"

    def act(self, obs: np.ndarray) -> int:
        rel_dx = float(obs[OBS_INDEX["rel_dx"]]) * 1200.0
        facing = float(obs[OBS_INDEX["self_facing"]])
        if (rel_dx > 18.0 and facing < 0) or (rel_dx < -18.0 and facing > 0):
            return int(Action.MOVE_RIGHT if rel_dx > 0 else Action.MOVE_LEFT)
        return int(Action.RANGED)


class L2AggressiveBot(FighterBot):
    """L2 sparring bot: closes distance, attacks, fires ranged, casts Bisha when Qi is ready."""

    name = "L2_Aggressive"
    track = "open"

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)
        self._step = 0

    def reset(self, fighter_id: str, opp_fighter_id: str, side: int, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed + side * 1337 + 31)
        self._step = 0

    def act(self, obs: np.ndarray) -> int:
        self._step += 1
        rel_dx = float(obs[OBS_INDEX["rel_dx"]]) * 1200.0
        rel_dy = float(obs[OBS_INDEX["rel_dy"]]) * 300.0
        facing = float(obs[OBS_INDEX["self_facing"]])
        qi = float(obs[OBS_INDEX["self_qi_ratio"]]) * 300.0
        can_escape = obs[OBS_INDEX["self_can_escape"]] > 0.5

        if can_escape and self._rng.random() < 0.25:
            return int(Action.ESCAPE)

        dist = abs(rel_dx)
        toward = Action.MOVE_RIGHT if rel_dx >= 0 else Action.MOVE_LEFT

        # Face opponent before attacking
        if (rel_dx > 20 and facing < 0) or (rel_dx < -20 and facing > 0):
            return int(toward)

        if qi >= 300.0 and dist < 280.0 and self._rng.random() < 0.35:
            return int(Action.BISHA_SUPER)
        if qi >= 100.0 and dist < 240.0 and self._rng.random() < 0.20:
            return int(Action.BISHA)

        if dist > 260.0:
            r = self._rng.random()
            if r < 0.14:
                return int(Action.RANGED)
            if r < 0.24:
                return int(Action.DASH)
            return int(toward)

        if rel_dy > 80.0 and dist < 130.0:
            return int(Action.SKILL_UP)

        if dist < 95.0:
            r = self._rng.random()
            if r < 0.48:
                return int(Action.ATTACK)
            if r < 0.62:
                return int(Action.SKILL_DOWN)
            if r < 0.72:
                return int(Action.THROW)
            if r < 0.85:
                return int(Action.SKILL_SPECIAL_DOWN)
            return int(Action.GUARD)

        return int(toward)


class L3TacticalBot(FighterBot):
    """L3 competitive scripted benchmark: archetype-aware (Ichigo/Naruto/Sasuke/Uryuu),
    uses Ghost Step combos, faction escapes, projectile guarding, and Sasuke counter baits.
    """

    name = "L3_Tactical"
    track = "open"

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)
        self._fighter_id = "ichigo"
        self._step = 0

    def reset(self, fighter_id: str, opp_fighter_id: str, side: int, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed + side * 4099 + 97)
        self._fighter_id = fighter_id
        self._step = 0

    def _enemy_projectile_threat(self, obs: np.ndarray) -> bool:
        base = OBS_INDEX["proj_start"]
        for slot in range(4):
            o = base + slot * 6
            if obs[o] > 0.5 and obs[o + 1] > 0.5:
                dx = float(obs[o + 2]) * 1200.0
                dy = float(obs[o + 3]) * 300.0
                vx = float(obs[o + 4]) * 25.0
                approaching = (dx > 0 and vx < -1.0) or (dx < 0 and vx > 1.0)
                if approaching and abs(dx) < 220.0 and abs(dy) < 95.0:
                    return True
        return False

    def act(self, obs: np.ndarray) -> int:
        self._step += 1
        rel_dx = float(obs[OBS_INDEX["rel_dx"]]) * 1200.0
        rel_dy = float(obs[OBS_INDEX["rel_dy"]]) * 300.0
        self_x = float(obs[OBS_INDEX["self_x"]]) * 1200.0
        facing = float(obs[OBS_INDEX["self_facing"]])
        stamina = float(obs[OBS_INDEX["self_stamina_ratio"]]) * 100.0
        qi = float(obs[OBS_INDEX["self_qi_ratio"]]) * 300.0
        can_ghost = obs[OBS_INDEX["self_can_ghost_step"]] > 0.5
        can_escape = obs[OBS_INDEX["self_can_escape"]] > 0.5
        combo_taken = float(obs[OBS_INDEX["self_combo_hits_taken"]]) * 10.0
        opp_state = round(float(obs[OBS_INDEX["opp_state"]]) * 14.0)
        opp_guarding = opp_state in (4, 7)
        opp_attacking = opp_state == 5
        self_state = round(float(obs[OBS_INDEX["self_state"]]) * 14.0)
        move_connected = obs[OBS_INDEX["self_move_connected"]] > 0.5

        dist = abs(rel_dx)
        toward = Action.MOVE_RIGHT if rel_dx >= 0 else Action.MOVE_LEFT
        away = Action.MOVE_LEFT if rel_dx >= 0 else Action.MOVE_RIGHT

        # 1. Tactical escape when getting comboed
        if can_escape and combo_taken >= 2.0:
            return int(Action.ESCAPE)

        # 2. Fast wake-up on knockdown
        if self_state == 9 and stamina >= 25.0:
            return int(Action.DASH)

        # 3. Ghost step extend / cross-up on confirmed attack
        if can_ghost and self._rng.random() < 0.35:
            return int(Action.GHOST_STEP)

        # 4. Combo cancel continuation
        if self_state == 5 and move_connected:
            if qi >= 100.0 and dist < 210.0 and self._rng.random() < 0.45:
                return int(Action.BISHA)
            if self._rng.random() < 0.72:
                return int(Action.ATTACK)
            return int(Action.SKILL_SPECIAL_DOWN if self._fighter_id != "sasuke" else Action.SKILL_SPECIAL_UP)

        # 5. Face opponent when not facing them
        if (rel_dx > 18.0 and facing < 0) or (rel_dx < -18.0 and facing > 0):
            return int(toward)

        # 6. React to incoming enemy projectiles
        if self._enemy_projectile_threat(obs):
            if self._fighter_id == "sasuke" and self._rng.random() < 0.45:
                return int(Action.ATTACK)  # Kusanagi sword deflect!
            if stamina > 35.0:
                return int(Action.GUARD if self._rng.random() < 0.65 else Action.JUMP)
            return int(Action.JUMP)

        # 7. Super / Bisha punish
        if qi >= 300.0 and dist < 320.0 and abs(rel_dy) < 90.0:
            return int(Action.BISHA_SUPER)
        if qi >= 100.0 and dist < 230.0 and abs(rel_dy) < 85.0 and self._rng.random() < 0.22:
            return int(Action.BISHA_UP if rel_dy > 70.0 else Action.BISHA)

        # 8. Archetype-specific neutral game
        if self._fighter_id == "uryuu":
            # Zoner: maintain 260..520px spacing, spam arrows & backstep SJ
            if dist < 130.0:
                if opp_guarding and dist < 68.0:
                    return int(Action.THROW)
                if stamina > 28.0 and self_x > 160.0 and self_x < 1040.0:
                    return int(Action.SKILL_DOWN)
                return int(Action.ATTACK)
            if rel_dy > 75.0 and dist < 260.0:
                return int(Action.SKILL_SPECIAL_UP if stamina > 35.0 else Action.SKILL_UP)
            if dist < 240.0 and stamina > 35.0 and self._rng.random() < 0.35:
                return int(Action.SKILL_SPECIAL_DOWN)
            if dist > 560.0:
                return int(toward)
            r = self._rng.random()
            if r < 0.55:
                return int(Action.RANGED)
            if r < 0.72:
                return int(Action.SKILL_SPECIAL_UP)
            return int(away if dist < 320.0 else toward)

        if self._fighter_id == "sasuke":
            # Counter technical: punish close rushes with Chidori Nagashi (SU), poke with WU
            if opp_attacking and dist < 135.0 and stamina > 30.0 and self._rng.random() < 0.42:
                return int(Action.SKILL_SPECIAL_DOWN)
            if 130.0 <= dist <= 235.0 and abs(rel_dy) < 70.0 and stamina > 30.0 and self._rng.random() < 0.32:
                return int(Action.SKILL_SPECIAL_UP)

        # Melee / All-rounder / Rushdown (Ichigo, Naruto, Sasuke close)
        if dist < 72.0 and opp_guarding:
            return int(Action.THROW if self._rng.random() < 0.65 else Action.SKILL_DOWN)

        if rel_dy > 75.0 and dist < 135.0:
            return int(Action.SKILL_SPECIAL_UP if self._fighter_id == "ichigo" and stamina > 32.0 else Action.SKILL_UP)

        if dist < 105.0:
            if opp_attacking and stamina > 38.0 and self._rng.random() < 0.30:
                return int(Action.GUARD)
            r = self._rng.random()
            if r < 0.52:
                return int(Action.ATTACK)
            if r < 0.72:
                return int(Action.SKILL_DOWN)
            if r < 0.86:
                return int(Action.SKILL_UP)
            return int(Action.THROW)

        if dist < 250.0:
            r = self._rng.random()
            if r < 0.25 and stamina > 30.0:
                return int(Action.SKILL_SPECIAL_DOWN if self._fighter_id != "sasuke" else Action.SKILL_SPECIAL_UP)
            if r < 0.40 and stamina > 30.0:
                return int(Action.DASH)
            if r < 0.52:
                return int(Action.RANGED)
            return int(toward)

        # Far range: close in or throw projectile
        r = self._rng.random()
        if r < 0.22 and stamina > 35.0:
            return int(Action.DASH)
        if r < 0.36:
            return int(Action.RANGED)
        if r < 0.44:
            return int(Action.JUMP)
        return int(toward)


def create_baseline_bot(level: str) -> FighterBot:
    key = level.strip().upper()
    if key in ("L0", "DUMMY", "L0_DUMMY"):
        return L0DummyBot()
    if key in ("L1", "RANDOM", "L1_RANDOM"):
        return L1RandomBot()
    if key in ("L1_SPAM_ATTACK", "SPAM_ATTACK", "SPAM_ATK"):
        return L1SpamAttackBot()
    if key in ("L1_SPAM_RANGED", "SPAM_RANGED", "SPAM_U"):
        return L1SpamRangedBot()
    if key in ("L2", "AGGRESSIVE", "L2_AGGRESSIVE"):
        return L2AggressiveBot()
    if key in ("L3", "TACTICAL", "L3_TACTICAL"):
        return L3TacticalBot()
    raise ValueError(
        f"Unknown built-in baseline bot '{level}'. "
        "Expected L0, L1, L1_SPAM_ATTACK, L1_SPAM_RANGED, L2, or L3."
    )
