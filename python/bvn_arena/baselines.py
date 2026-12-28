from __future__ import annotations

import numpy as np

from .bot_api import FighterBot
from .constants import Action, NUM_ACTIONS, OBS_INDEX, RULES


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
        combo_taken = round(float(obs[OBS_INDEX["self_combo_hits_taken"]]) * RULES["combo_max_hits"])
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
            return int(Action.GHOST_RISE if rel_dy > 0 or (self_state == 5 and dist < 45 and self._rng.random() < 0.3)
                       else Action.GHOST_DOWN)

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

        if rel_dy > 95.0 and dist < 165.0:
            if self._rng.random() < 0.65:
                return int(Action.JUMP)
            return int(Action.SKILL_SPECIAL_UP if self._fighter_id in ("ichigo", "naruto", "sasuke") else Action.SKILL_UP)

        if rel_dy < -75.0 and dist < 165.0:
            return int(Action.JUMP_DOWN if self._rng.random() < 0.70 else toward)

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


_FIGHTER_MOVE_NAMES: dict[str, tuple[str, ...]] = {
    "ichigo": (
        "air_attack", "air_bisha", "air_ranged",
        "attack_1", "attack_2", "attack_3",
        "bisha", "bisha_super", "bisha_up",
        "ranged", "skill_down", "skill_special_down", "skill_special_up", "skill_up", "throw", "throw_skill",
    ),
    "naruto": (
        "air_attack", "air_bisha", "air_ranged",
        "attack_1", "attack_2", "attack_3",
        "bisha", "bisha_super", "bisha_up",
        "ranged", "skill_down", "skill_special_down", "skill_special_up", "skill_up", "throw", "throw_skill", "z_attack_4",
    ),
    "sasuke": (
        "air_attack", "air_bisha", "air_ranged",
        "attack_1", "attack_2", "attack_3",
        "bisha", "bisha_super", "bisha_up",
        "counter_chidori", "ranged", "skill_down", "skill_special_down",
        "skill_special_up", "skill_up", "throw", "throw_skill", "z_attack_4",
    ),
    "uryuu": (
        "air_attack", "air_bisha", "air_ranged",
        "attack_1", "attack_2", "attack_3",
        "bisha", "bisha_super", "bisha_up",
        "ranged", "skill_down", "skill_special_down", "skill_special_up", "skill_up", "throw", "throw_skill",
    ),
}

_NORMAL_MOVES = frozenset({"", "attack_1", "attack_2", "attack_3", "z_attack_4", "air_attack", "throw"})


class _OriginalComBot(FighterBot):
    """Benchmark bot adapted from original BVN FighterAILogic.as (Levels 5 & 6).

    Strictly obeys Arena's fair 15-frame delayed 84-dim observation contract and zero-leak
    action_mask (never reads un-delayed engine memory).
    - Level 5 (VERY_HARD): generic cross-character AI (no fighter-specific AImain), solid
      fundamentals, reliable 3-hit confirms, escapes, and basic projectile defense.
    - Level 6 (HELL): delay-aware physics prediction on legal obs, dash-cancel pressure,
      4-fighter AImain specialization, B4 anti-repeat combo routing, directional ghost-step
      within damage-scaling budget, Sasuke counter/retap & Uryuu B12 air aiming.
    """

    track = "open"
    ai_level: int = 5

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)
        self._fighter_id = "ichigo"
        self._opp_fighter_id = "naruto"
        self._step = 0
        self._prev_action = int(Action.NOOP)
        self._combo_used_skills: set[str] = set()
        self._ghost_used_in_combo = 0
        self._guard_hold_frames = 0
        self._just_woke_up = 0

    def reset(self, fighter_id: str, opp_fighter_id: str, side: int, seed: int = 0) -> None:
        salt = 6151 if self.ai_level == 5 else 9209
        self._rng = np.random.default_rng(int(seed) + int(side) * salt + self.ai_level * 131)
        self._fighter_id = fighter_id
        self._opp_fighter_id = opp_fighter_id
        self._step = 0
        self._prev_action = int(Action.NOOP)
        self._combo_used_skills = set()
        self._ghost_used_in_combo = 0
        self._guard_hold_frames = 0
        self._just_woke_up = 0

    def _move_name(self, move_id: int) -> str:
        names = _FIGHTER_MOVE_NAMES.get(self._fighter_id)
        if names is not None and 0 <= move_id < len(names):
            return names[move_id]
        return ""

    def _prob(self, very_hard: float, hell: float) -> bool:
        """Mirror FighterAILogicBase.getAIResult(..., a5, a6) on the 0..10 scale."""
        threshold = very_hard if self.ai_level <= 5 else hell
        return float(self._rng.random() * 10.0) < threshold

    @staticmethod
    def _allowed(mask: np.ndarray | None, action: Action) -> bool:
        return True if mask is None else bool(mask[int(action)])

    def _pick(self, action: Action, mask: np.ndarray | None, fallback: Action = Action.NOOP) -> int:
        chosen = int(action if self._allowed(mask, action) else (fallback if self._allowed(mask, fallback) else Action.NOOP))
        self._prev_action = chosen
        return chosen

    def _face_and_pick(
        self,
        action: Action,
        *,
        facing_opp: bool,
        on_ground: bool,
        self_state: int,
        toward: Action,
        mask: np.ndarray | None,
    ) -> int:
        """Turn toward opponent before committing to an attack/guard (avoids back-hit / whiff without spin bugs)."""
        if not facing_opp and on_ground and self_state in (0, 1) and self._allowed(mask, toward):
            return self._pick(toward, mask)
        return self._pick(action, mask)

    @staticmethod
    def _enemy_projectile_info(obs: np.ndarray, *, predict_delay: bool) -> tuple[bool, bool, float]:
        """Return (imminent_threat, mid_threat, min_abs_dx) for approaching enemy projectiles.

        When predict_delay=True (HELL), projects constant-velocity enemy projectiles forward
        by obs_delay_frames (pure math on delayed obs, 100% legal) to estimate real arrival.
        """
        base = OBS_INDEX["proj_start"]
        delay_frames = float(obs[OBS_INDEX["obs_delay_sec"]]) * 60.0 if predict_delay else 0.0
        imminent = False
        mid_threat = False
        min_dx = 9999.0
        for slot in range(4):
            o = base + slot * 6
            if obs[o] > 0.5 and obs[o + 1] > 0.5:
                dx = float(obs[o + 2]) * 1200.0
                dy = float(obs[o + 3]) * 300.0
                vx = float(obs[o + 4]) * 25.0
                vy = float(obs[o + 5]) * 25.0
                approaching = (dx > 0.0 and vx < -0.5) or (dx < 0.0 and vx > 0.5)
                if not approaching:
                    continue
                pred_dx = dx + vx * delay_frames
                pred_dy = dy + vy * delay_frames
                # Still approaching or just arriving on our hurtbox
                if (dx > 0.0 and pred_dx < -55.0) or (dx < 0.0 and pred_dx > 55.0):
                    continue
                if abs(pred_dy) < 100.0:
                    adx = abs(pred_dx)
                    if adx < min_dx:
                        min_dx = adx
                    if adx < (135.0 if predict_delay else 190.0):
                        imminent = True
                    elif adx < 290.0:
                        mid_threat = True
        return imminent, mid_threat, min_dx

    def act(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        self._step += 1
        hell = self.ai_level >= 6

        rel_dx = float(obs[OBS_INDEX["rel_dx"]]) * 1200.0
        rel_dy = float(obs[OBS_INDEX["rel_dy"]]) * 300.0
        self_x = float(obs[OBS_INDEX["self_x"]]) * 1200.0
        self_y = float(obs[OBS_INDEX["self_y"]]) * 300.0
        self_hp = float(obs[OBS_INDEX["self_hp_ratio"]])
        facing = float(obs[OBS_INDEX["self_facing"]])
        stamina = float(obs[OBS_INDEX["self_stamina_ratio"]]) * 100.0
        overload = obs[OBS_INDEX["self_stamina_overload"]] > 0.5
        qi = float(obs[OBS_INDEX["self_qi_ratio"]]) * 300.0
        can_ghost = obs[OBS_INDEX["self_can_ghost_step"]] > 0.5
        can_escape = obs[OBS_INDEX["self_can_escape"]] > 0.5
        on_ground = obs[OBS_INDEX["self_on_ground"]] > 0.5
        self_state = round(float(obs[OBS_INDEX["self_state"]]) * 14.0)
        self_state_frame = round(float(obs[OBS_INDEX["self_state_frame"]]) * 60.0)
        in_counter = obs[OBS_INDEX["self_in_counter"]] > 0.5
        move_id = round(float(obs[OBS_INDEX["self_move_id"]]) * 18.0)
        move_connected = obs[OBS_INDEX["self_move_connected"]] > 0.5
        combo_taken = round(float(obs[OBS_INDEX["self_combo_hits_taken"]]) * RULES["combo_max_hits"])

        opp_hp_ratio = float(obs[OBS_INDEX["opp_hp_ratio"]])
        opp_vx = float(obs[OBS_INDEX["opp_vx"]]) * 25.0
        opp_state = round(float(obs[OBS_INDEX["opp_state"]]) * 14.0)
        opp_escape_cd = float(obs[OBS_INDEX["opp_escape_cd_ratio"]])
        opp_guarding = opp_state in (4, 7)
        opp_attacking = opp_state == 5
        opp_hurt = opp_state in (6, 8)

        # Delay-aware horizontal lead in HELL mode (clamped so it anticipates without whiffing)
        lead = float(np.clip(opp_vx * 7.5, -120.0, 120.0)) if hell else 0.0
        eff_dx = rel_dx + lead
        dist = abs(rel_dx)
        eff_dist = abs(eff_dx)
        toward = Action.MOVE_RIGHT if rel_dx >= 0.0 else Action.MOVE_LEFT
        away = Action.MOVE_LEFT if rel_dx >= 0.0 else Action.MOVE_RIGHT
        facing_opp = (rel_dx >= -18.0 and facing > 0.0) or (rel_dx <= 18.0 and facing < 0.0)
        near_corner = (self_x < 155.0 and away == Action.MOVE_LEFT) or (self_x > 1045.0 and away == Action.MOVE_RIGHT)

        if self_state not in (5, 13) and not opp_hurt:
            self._combo_used_skills.clear()
            self._ghost_used_in_combo = 0
        if self_state not in (4, 7):
            self._guard_hold_frames = 0
        if self_state == 10:
            self._just_woke_up = 4
        elif self._just_woke_up > 0:
            self._just_woke_up -= 1

        move_name = self._move_name(move_id) if self_state == 5 else ""

        # 0. Faction escape under combo pressure (FighterAILogic.updateSpecialSkill)
        if can_escape and self._allowed(action_mask, Action.ESCAPE):
            if hell:
                if combo_taken >= 2.0 or (combo_taken >= 1.0 and self_hp < 0.35):
                    return self._pick(Action.ESCAPE, action_mask)
            else:
                if (combo_taken >= 2.0 and self._prob(7.0, 10.0)) or (combo_taken >= 3.0 and self._prob(9.5, 10.0)):
                    return self._pick(Action.ESCAPE, action_mask)

        # 1. Fast wake-up on normal knockdown (FighterAILogic.updateHurtAI)
        if self_state == 9:
            if self._allowed(action_mask, Action.DASH) and stamina > (48.0 if not hell else 30.0):
                if hell or (dist <= 105.0 and self._prob(5.0, 10.0)) or self._prob(2.5, 10.0):
                    return self._pick(Action.DASH, action_mask)
            return self._pick(Action.NOOP, action_mask)

        # 1b. Invulnerable wakeup reversal only (never blind-guard into throws!)
        if self._just_woke_up > 0 and self_state in (0, 1) and on_ground and min(dist, eff_dist) < 110.0:
            if hell:
                if qi >= 300.0 and self._allowed(action_mask, Action.BISHA_SUPER):
                    return self._face_and_pick(Action.BISHA_SUPER, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if qi >= 100.0 and self._allowed(action_mask, Action.BISHA):
                    return self._face_and_pick(Action.BISHA, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if self._fighter_id == "ichigo" and stamina >= 32.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            else:
                if qi >= 100.0 and self._allowed(action_mask, Action.BISHA) and self._prob(3.5, 10.0):
                    return self._face_and_pick(Action.BISHA, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)

        # 2. Sasuke forced Chidori release inside counter stance (B11, HELL only)
        if hell and self._fighter_id == "sasuke" and in_counter and qi >= 100.0 and min(dist, eff_dist) < 108.0:
            if self._prev_action == int(Action.SKILL_SPECIAL_DOWN):
                return self._pick(Action.NOOP, action_mask)
            if self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN):
                return self._pick(Action.SKILL_SPECIAL_DOWN, action_mask)

        # 3. Confirmed combo routing, bisha finish, and ghost-step cancel
        if self_state == 5 and move_connected:
            return self._combo_followup(
                hell=hell,
                dist=dist,
                eff_dist=eff_dist,
                rel_dy=rel_dy,
                qi=qi,
                stamina=stamina,
                overload=overload,
                on_ground=on_ground,
                can_ghost=can_ghost,
                move_name=move_name,
                opp_hp_ratio=opp_hp_ratio,
                opp_guarding=opp_guarding,
                opp_escape_cd=opp_escape_cd,
                action_mask=action_mask,
                toward=toward,
            )

        # 3b. Uryuu air arrow aiming during startup window only (B12, HELL only)
        if hell and self._fighter_id == "uryuu" and self_state == 5 and not on_ground and self_state_frame <= 7:
            if move_name in ("air_attack", "air_ranged", "air_bisha"):
                if rel_dy < -25.0 and self._allowed(action_mask, Action.JUMP_DOWN):
                    return self._pick(Action.JUMP_DOWN, action_mask)
                if rel_dy > 35.0 and self._allowed(action_mask, Action.JUMP):
                    return self._pick(Action.JUMP, action_mask)

        # 3c. Dash-cancel into attack/bisha at frame 4+ (HELL only — huge Arena advantage!)
        if hell and self_state == 3 and self._allowed(action_mask, Action.ATTACK):
            close_d = min(dist, eff_dist)
            if facing_opp and abs(rel_dy) < 85.0:
                if qi >= 300.0 and close_d < 260.0 and self._allowed(action_mask, Action.BISHA_SUPER):
                    return self._pick(Action.BISHA_SUPER, action_mask)
                if qi >= 100.0 and close_d < 175.0 and self._fighter_id in ("naruto", "sasuke") and self._allowed(action_mask, Action.BISHA) and self._prob(0.0, 5.5):
                    return self._pick(Action.BISHA, action_mask)
                if self._fighter_id == "sasuke" and 105.0 <= close_d <= 220.0 and stamina > 25.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._pick(Action.SKILL_SPECIAL_UP, action_mask)
                if close_d < 98.0:
                    if opp_guarding and close_d < 62.0 and self._allowed(action_mask, Action.THROW):
                        return self._pick(Action.THROW, action_mask)
                    return self._pick(Action.ATTACK, action_mask)
                if close_d < 155.0 and self._fighter_id in ("ichigo", "naruto") and stamina > 32.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN) and self._prob(0.0, 4.5):
                    return self._pick(Action.SKILL_SPECIAL_DOWN, action_mask)
            return self._pick(Action.NOOP, action_mask)

        # 4. Guard release discipline (hold through active blockstun, counter-punish on release)
        if self_state in (4, 7):
            self._guard_hold_frames += 1
            imminent_proj, _, _ = self._enemy_projectile_info(obs, predict_delay=hell)
            if self_state == 7 and stamina > 18.0 and self._allowed(action_mask, Action.GUARD):
                # Stay guarded during active blockstun; dash-out if stamina is high and cornered
                if hell and stamina > 55.0 and near_corner and self._allowed(action_mask, Action.DASH):
                    return self._pick(Action.DASH, action_mask)
                return self._pick(Action.GUARD, action_mask)
            max_hold = 4 if hell else 6
            if imminent_proj and stamina > 28.0 and self._guard_hold_frames < 14 and self._allowed(action_mask, Action.GUARD):
                return self._pick(Action.GUARD, action_mask)
            if self._guard_hold_frames < max_hold and opp_attacking and dist < 110.0 and stamina > 38.0 and self._allowed(action_mask, Action.GUARD):
                return self._pick(Action.GUARD, action_mask)
            return self._pick(Action.NOOP, action_mask)

        # 5. Incoming projectile defense / Sasuke sword deflect
        imminent_proj, mid_proj, _ = self._enemy_projectile_info(obs, predict_delay=hell)
        if imminent_proj:
            if hell and self._fighter_id == "sasuke" and on_ground and self._allowed(action_mask, Action.ATTACK):
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if on_ground and stamina > 32.0 and not overload and self._allowed(action_mask, Action.GUARD):
                if self._prob(7.5, 9.0):
                    return self._face_and_pick(Action.GUARD, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if self._allowed(action_mask, Action.JUMP):
                return self._pick(Action.JUMP, action_mask)
            if stamina > 30.0 and self._allowed(action_mask, Action.DASH):
                return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)

        # 6. Airborne actions
        if not on_ground:
            if hell and self._fighter_id == "uryuu":
                if qi >= 100.0 and dist < 390.0 and rel_dy < 25.0 and self._allowed(action_mask, Action.BISHA) and self._prob(0.0, 6.0):
                    return self._pick(Action.BISHA, action_mask)
                # Uryuu air_attack fires a 19px/f arrow for ZERO stamina!
                if dist < 500.0 and self._allowed(action_mask, Action.ATTACK):
                    return self._pick(Action.ATTACK, action_mask)
                if dist < 440.0 and stamina > 48.0 and self._allowed(action_mask, Action.RANGED):
                    return self._pick(Action.RANGED, action_mask)
            if qi >= 100.0 and dist < 175.0 and rel_dy < 10.0 and self._allowed(action_mask, Action.BISHA) and self._prob(2.0, 6.0):
                return self._pick(Action.BISHA, action_mask)
            if dist < 110.0 and abs(rel_dy) < 85.0 and self._allowed(action_mask, Action.ATTACK):
                return self._pick(Action.ATTACK, action_mask)
            if dist < 240.0 and rel_dy < -10.0 and self._allowed(action_mask, Action.RANGED) and self._prob(1.5, 3.5):
                return self._pick(Action.RANGED, action_mask)
            return self._pick(away if (hell and self._fighter_id == "uryuu" and dist < 220.0 and not near_corner) else toward, action_mask)

        # 7. Super / Bisha punish windows
        close_d = min(dist, eff_dist)
        if qi >= 300.0 and self._allowed(action_mask, Action.BISHA_SUPER) and abs(rel_dy) < 95.0:
            super_range = 650.0 if (hell and self._fighter_id == "uryuu") else (310.0 if self._fighter_id == "sasuke" else 360.0)
            if close_d < super_range and self._prob(4.0, 9.0):
                return self._face_and_pick(Action.BISHA_SUPER, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
        if qi >= 100.0 and self._allowed(action_mask, Action.BISHA) and abs(rel_dy) < 80.0:
            if hell and self._fighter_id == "uryuu" and 140.0 <= dist <= 580.0 and self._prob(0.0, 5.5):
                return self._face_and_pick(Action.BISHA, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if hell and self._fighter_id in ("naruto", "sasuke") and close_d < 210.0 and self._prob(0.0, 4.5):
                return self._face_and_pick(Action.BISHA, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if close_d < 230.0 and self._prob(1.8, 3.5):
                return self._face_and_pick(Action.BISHA, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
        if qi >= 100.0 and rel_dy > 75.0 and dist < 165.0 and self._allowed(action_mask, Action.BISHA_UP) and self._prob(2.0, 6.0):
            return self._face_and_pick(Action.BISHA_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)

        # 8. Platform drop-down when opponent is grounded below
        if self._allowed(action_mask, Action.JUMP_DOWN) and rel_dy < -65.0 and self._prob(4.0, 7.5):
            return self._pick(Action.JUMP_DOWN, action_mask)

        # 9. Neutral game: Level 6 (HELL) enables full character AImain; Level 5 (VERY_HARD) uses generic logic
        if hell:
            return self._hell_character_neutral(
                dist=dist,
                eff_dist=eff_dist,
                rel_dy=rel_dy,
                stamina=stamina,
                overload=overload,
                opp_guarding=opp_guarding,
                opp_attacking=opp_attacking,
                mid_proj=mid_proj,
                near_corner=near_corner,
                facing_opp=facing_opp,
                on_ground=on_ground,
                self_state=self_state,
                toward=toward,
                away=away,
                action_mask=action_mask,
            )

        return self._very_hard_generic_neutral(
            dist=dist,
            rel_dy=rel_dy,
            stamina=stamina,
            opp_guarding=opp_guarding,
            opp_attacking=opp_attacking,
            mid_proj=mid_proj,
            facing_opp=facing_opp,
            on_ground=on_ground,
            self_state=self_state,
            toward=toward,
            action_mask=action_mask,
        )

    def _combo_followup(
        self,
        *,
        hell: bool,
        dist: float,
        eff_dist: float,
        rel_dy: float,
        qi: float,
        stamina: float,
        overload: bool,
        on_ground: bool,
        can_ghost: bool,
        move_name: str,
        opp_hp_ratio: float,
        opp_guarding: bool,
        opp_escape_cd: float,
        action_mask: np.ndarray | None,
        toward: Action,
    ) -> int:
        # Track non-normal skills used inside this combo to avoid B4 repeat-skill zero-damage protection
        if hell and move_name not in _NORMAL_MOVES:
            self._combo_used_skills.add(move_name)

        is_heavy_step = move_name in (
            "attack_3", "z_attack_4", "skill_down", "skill_up",
            "skill_special_down", "skill_special_up", "ranged", "air_attack", "air_ranged",
        )

        # Bisha / Super cancel confirmation
        if qi >= 300.0 and dist < 290.0 and abs(rel_dy) < 95.0 and self._allowed(action_mask, Action.BISHA_SUPER):
            if self._prob(7.0, 10.0):
                return self._pick(Action.BISHA_SUPER, action_mask)
        bisha_gate = 100.0 if (opp_hp_ratio <= 0.35 or opp_escape_cd > 0.05 or hell) else 150.0
        if qi >= bisha_gate and dist < 250.0 and self._allowed(action_mask, Action.BISHA):
            if (is_heavy_step or not on_ground) and self._prob(5.5, 9.5):
                return self._pick(Action.BISHA, action_mask)

        # Directional cancels are now atomic actions. Prefer the direction that
        # matches the target's height; never consume a jump as a modifier.
        ghost = Action.GHOST_RISE if rel_dy > 0.0 else Action.GHOST_DOWN
        if can_ghost and not overload and stamina >= 38.0 and self._allowed(action_mask, ghost):
            if hell and self._ghost_used_in_combo < (2 if qi >= 160.0 else 1):
                if is_heavy_step and qi >= 75.0 and self._prob(0.0, 5.2):
                    self._ghost_used_in_combo += 1
                    return self._pick(ghost, action_mask)
            elif not hell and is_heavy_step and self._prob(0.8, 0.0):
                return self._pick(ghost, action_mask)

        # Air combo cancel
        if not on_ground:
            if qi >= 100.0 and self._allowed(action_mask, Action.BISHA) and self._prob(5.0, 9.5):
                return self._pick(Action.BISHA, action_mask)
            if self._allowed(action_mask, Action.RANGED) and self._prob(6.5, 9.5):
                return self._pick(Action.RANGED, action_mask)
            return self._pick(toward, action_mask)

        # Ground combo chains (each fighter returns cleanly — no accidental fall-through!)
        if hell:
            if self._fighter_id == "uryuu":
                if move_name in ("attack_1", "attack_2") and self._allowed(action_mask, Action.ATTACK):
                    return self._pick(Action.ATTACK, action_mask)
                if dist < 130.0 and stamina > 32.0 and "skill_down" not in self._combo_used_skills and self._allowed(action_mask, Action.SKILL_DOWN):
                    return self._pick(Action.SKILL_DOWN, action_mask)
                if "ranged" not in self._combo_used_skills and stamina > 26.0 and self._allowed(action_mask, Action.RANGED):
                    return self._pick(Action.RANGED, action_mask)
                return self._pick(Action.NOOP, action_mask)
            if self._fighter_id == "sasuke":
                if move_name in ("attack_1", "attack_2", "attack_3") and self._allowed(action_mask, Action.ATTACK):
                    return self._pick(Action.ATTACK, action_mask)
                if "skill_special_up" not in self._combo_used_skills and stamina > 30.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._pick(Action.SKILL_SPECIAL_UP, action_mask)
                if "ranged" not in self._combo_used_skills and stamina > 26.0 and self._allowed(action_mask, Action.RANGED):
                    return self._pick(Action.RANGED, action_mask)
                return self._pick(Action.NOOP, action_mask)
            if self._fighter_id == "naruto":
                if move_name in ("attack_1", "attack_2") and self._allowed(action_mask, Action.ATTACK):
                    return self._pick(Action.ATTACK, action_mask)
                if "skill_special_down" not in self._combo_used_skills and stamina > 32.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN):
                    return self._pick(Action.SKILL_SPECIAL_DOWN, action_mask)
                if "skill_special_up" not in self._combo_used_skills and stamina > 30.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._pick(Action.SKILL_SPECIAL_UP, action_mask)
                if "skill_down" not in self._combo_used_skills and self._allowed(action_mask, Action.SKILL_DOWN):
                    return self._pick(Action.SKILL_DOWN, action_mask)
                return self._pick(Action.NOOP, action_mask)
            # Ichigo optimal chain
            if move_name in ("attack_1", "attack_2") and self._allowed(action_mask, Action.ATTACK):
                return self._pick(Action.ATTACK, action_mask)
            if "skill_special_down" not in self._combo_used_skills and stamina > 30.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN):
                return self._pick(Action.SKILL_SPECIAL_DOWN, action_mask)
            if "skill_special_up" not in self._combo_used_skills and stamina > 32.0 and dist < 95.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                return self._pick(Action.SKILL_SPECIAL_UP, action_mask)
            if "ranged" not in self._combo_used_skills and stamina > 26.0 and self._allowed(action_mask, Action.RANGED):
                return self._pick(Action.RANGED, action_mask)
            return self._pick(Action.NOOP, action_mask)

        # VERY_HARD generic hit confirm (faithful Level 5: ~75% normal chain)
        if move_name in ("attack_1", "attack_2") and self._prob(7.5, 10.0) and self._allowed(action_mask, Action.ATTACK):
            return self._pick(Action.ATTACK, action_mask)
        if stamina > 35.0 and self._prob(4.0, 9.0) and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN):
            return self._pick(Action.SKILL_SPECIAL_DOWN, action_mask)
        if self._prob(4.5, 10.0) and self._allowed(action_mask, Action.RANGED):
            return self._pick(Action.RANGED, action_mask)
        return self._pick(Action.NOOP, action_mask)

    def _very_hard_generic_neutral(
        self,
        *,
        dist: float,
        rel_dy: float,
        stamina: float,
        opp_guarding: bool,
        opp_attacking: bool,
        mid_proj: bool,
        facing_opp: bool,
        on_ground: bool,
        self_state: int,
        toward: Action,
        action_mask: np.ndarray | None,
    ) -> int:
        # Generic anti-air
        if rel_dy > 75.0 and dist < 130.0 and self._allowed(action_mask, Action.SKILL_UP) and self._prob(6.5, 10.0):
            return self._face_and_pick(Action.SKILL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)

        # Close combat (~95px)
        if dist < 95.0:
            if opp_guarding and dist < 64.0 and self._allowed(action_mask, Action.THROW) and self._prob(6.5, 10.0):
                return self._face_and_pick(Action.THROW, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            r = self._rng.random()
            if r < 0.50 and self._allowed(action_mask, Action.ATTACK):
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.68 and self._allowed(action_mask, Action.SKILL_DOWN):
                return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.80 and stamina > 32.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN):
                return self._face_and_pick(Action.SKILL_SPECIAL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.90 and dist < 64.0 and self._allowed(action_mask, Action.THROW):
                return self._face_and_pick(Action.THROW, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if stamina > 35.0 and self._allowed(action_mask, Action.GUARD):
                return self._face_and_pick(Action.GUARD, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            return self._pick(toward, action_mask)

        # Mid range (95..250px): walk in cleanly, modest poke rate
        if dist < 250.0:
            if mid_proj and self._allowed(action_mask, Action.JUMP) and self._prob(2.0, 5.0):
                return self._pick(Action.JUMP, action_mask)
            r = self._rng.random()
            if r < 0.05 and self._allowed(action_mask, Action.RANGED):
                return self._face_and_pick(Action.RANGED, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.09 and stamina > 48.0 and self._allowed(action_mask, Action.DASH):
                return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            return self._pick(toward, action_mask)

        # Far range: approach cleanly
        if stamina >= 60.0 and self._allowed(action_mask, Action.DASH) and self._prob(1.6, 5.0):
            return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
        if self._allowed(action_mask, Action.RANGED) and self._prob(1.0, 2.5):
            return self._face_and_pick(Action.RANGED, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
        return self._pick(toward, action_mask)

    def _hell_character_neutral(
        self,
        *,
        dist: float,
        eff_dist: float,
        rel_dy: float,
        stamina: float,
        overload: bool,
        opp_guarding: bool,
        opp_attacking: bool,
        mid_proj: bool,
        near_corner: bool,
        facing_opp: bool,
        on_ground: bool,
        self_state: int,
        toward: Action,
        away: Action,
        action_mask: np.ndarray | None,
    ) -> int:
        close_d = min(dist, eff_dist)

        # 1. Uryuu AImain: high-tempo arrow pressure + backstep SJ space control + 0-stam jump arrows
        if self._fighter_id == "uryuu":
            if close_d < 102.0:
                if opp_guarding and dist < 60.0 and self._allowed(action_mask, Action.THROW):
                    return self._face_and_pick(Action.THROW, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                r = self._rng.random()
                if r < 0.78 and self._allowed(action_mask, Action.ATTACK):
                    return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if r < 0.92 and stamina > 40.0 and not near_corner and self._allowed(action_mask, Action.SKILL_DOWN):
                    return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if rel_dy > 55.0 and dist < 310.0:
                if stamina > 42.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if stamina > 32.0 and self._allowed(action_mask, Action.SKILL_UP):
                    return self._face_and_pick(Action.SKILL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if close_d < 220.0:
                # Backstep SJ keeps rushdowners out while dealing 48dmg arrow hitstun!
                if stamina > 38.0 and not near_corner and self._allowed(action_mask, Action.SKILL_DOWN) and self._prob(0.0, 6.2):
                    return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if stamina > 32.0 and self._allowed(action_mask, Action.RANGED) and self._prob(0.0, 6.5):
                    return self._face_and_pick(Action.RANGED, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if self._allowed(action_mask, Action.JUMP):
                    return self._pick(Action.JUMP, action_mask)
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if dist > 600.0:
                return self._pick(toward, action_mask)
            # Optimal zoning band (220..600px): relentless arrows while avoiding <30 overload
            if stamina <= 36.0:
                if self._allowed(action_mask, Action.JUMP) and self._prob(0.0, 5.5):
                    return self._pick(Action.JUMP, action_mask)
                return self._pick(away if (dist < 320.0 and not near_corner) else toward, action_mask)
            r = self._rng.random()
            if r < 0.70 and self._allowed(action_mask, Action.RANGED):
                return self._face_and_pick(Action.RANGED, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.84 and stamina > 48.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.94 and self._allowed(action_mask, Action.JUMP):
                return self._pick(Action.JUMP, action_mask)
            return self._pick(away if (dist < 330.0 and not near_corner) else toward, action_mask)

        # 2. Sasuke AImain: 230px Chidori Spear wall + 5f 4-hit sword + clean stamina floor (>30)
        if self._fighter_id == "sasuke":
            if rel_dy > 65.0 and dist < 150.0 and self._allowed(action_mask, Action.SKILL_UP):
                return self._face_and_pick(Action.SKILL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if close_d < 102.0:
                if opp_guarding and dist < 64.0 and self._allowed(action_mask, Action.THROW):
                    return self._face_and_pick(Action.THROW, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                r = self._rng.random()
                if r < 0.80 and self._allowed(action_mask, Action.ATTACK):
                    return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if r < 0.94 and self._allowed(action_mask, Action.SKILL_DOWN):
                    return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if stamina > 36.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if 102.0 <= close_d <= 228.0 and abs(rel_dy) < 70.0:
                if stamina > 32.0 and not overload and self._allowed(action_mask, Action.SKILL_SPECIAL_UP) and self._prob(0.0, 5.8):
                    return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if stamina > 40.0 and not overload and dist > 140.0 and self._allowed(action_mask, Action.DASH) and self._prob(0.0, 3.0):
                    return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                return self._pick(toward, action_mask)

        # 3. Naruto AImain: high-speed rushdown, 5f normals, lunge SJ/SU Rasengan shred
        if self._fighter_id == "naruto":
            if rel_dy > 65.0 and dist < 130.0 and self._allowed(action_mask, Action.SKILL_UP):
                return self._face_and_pick(Action.SKILL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if close_d < 95.0:
                if opp_guarding and dist < 62.0 and self._allowed(action_mask, Action.THROW):
                    return self._face_and_pick(Action.THROW, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                r = self._rng.random()
                if r < 0.72 and self._allowed(action_mask, Action.ATTACK):
                    return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if r < 0.86 and self._allowed(action_mask, Action.SKILL_DOWN):
                    return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if r < 0.94 and stamina > 32.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                    return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if stamina > 34.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN):
                    return self._face_and_pick(Action.SKILL_SPECIAL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if 95.0 <= close_d < 215.0:
                if stamina > 34.0 and not overload and self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN) and self._prob(0.0, 3.6):
                    return self._face_and_pick(Action.SKILL_SPECIAL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if stamina > 40.0 and not overload and self._allowed(action_mask, Action.DASH) and self._prob(0.0, 3.5):
                    return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                if close_d < 130.0 and self._allowed(action_mask, Action.SKILL_DOWN) and self._prob(0.0, 2.8):
                    return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
                return self._pick(toward, action_mask)

        # 4. Ichigo AImain (and shared melee midrange/far approach)
        if rel_dy > 62.0 and dist < 135.0:
            if self._fighter_id == "ichigo" and stamina > 32.0 and self._allowed(action_mask, Action.SKILL_SPECIAL_UP):
                return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if self._allowed(action_mask, Action.SKILL_UP):
                return self._face_and_pick(Action.SKILL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)

        if close_d < 105.0:
            if opp_guarding and dist < 64.0 and self._allowed(action_mask, Action.THROW):
                return self._face_and_pick(Action.THROW, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if self._fighter_id == "ichigo" and opp_attacking and close_d < 86.0 and stamina > 34.0 and not overload and self._allowed(action_mask, Action.SKILL_SPECIAL_UP) and self._prob(0.0, 3.5):
                return self._face_and_pick(Action.SKILL_SPECIAL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            r = self._rng.random()
            if r < 0.74 and self._allowed(action_mask, Action.ATTACK):
                return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.90 and self._allowed(action_mask, Action.SKILL_DOWN):
                return self._face_and_pick(Action.SKILL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if r < 0.96 and self._allowed(action_mask, Action.SKILL_UP):
                return self._face_and_pick(Action.SKILL_UP, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            return self._face_and_pick(Action.ATTACK, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)

        if close_d < 245.0:
            if mid_proj and self._allowed(action_mask, Action.JUMP) and self._prob(0.0, 3.5):
                return self._pick(Action.JUMP, action_mask)
            if self._fighter_id == "ichigo" and stamina > 32.0 and not overload and 105.0 <= close_d <= 200.0:
                if self._allowed(action_mask, Action.SKILL_SPECIAL_DOWN) and self._prob(0.0, 4.0):
                    return self._face_and_pick(Action.SKILL_SPECIAL_DOWN, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if stamina > 40.0 and not overload and self._allowed(action_mask, Action.DASH) and self._prob(0.0, 3.0):
                return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            if self._allowed(action_mask, Action.RANGED) and stamina > 32.0 and self._prob(0.0, 1.6):
                return self._face_and_pick(Action.RANGED, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
            return self._pick(toward, action_mask)

        # Far range gap close
        if mid_proj and self._allowed(action_mask, Action.JUMP) and self._prob(0.0, 4.0):
            return self._pick(Action.JUMP, action_mask)
        if stamina > 42.0 and not overload and self._allowed(action_mask, Action.DASH) and self._prob(0.0, 3.5):
            return self._face_and_pick(Action.DASH, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
        if self._fighter_id == "ichigo" and stamina > 32.0 and self._allowed(action_mask, Action.RANGED) and self._prob(0.0, 2.0):
            return self._face_and_pick(Action.RANGED, facing_opp=facing_opp, on_ground=on_ground, self_state=self_state, toward=toward, mask=action_mask)
        return self._pick(toward, action_mask)


class ComVeryHardBot(_OriginalComBot):
    """Low-tier benchmark adapted from original BVN VERY HARD (Level 5, generic AI, 15f delay)."""

    name = "COM_VeryHard"
    ai_level = 5


class ComHellBot(_OriginalComBot):
    """Mid-tier benchmark adapted from original BVN HELL (Level 6, character AImain, 15f delay)."""

    name = "COM_Hell"
    ai_level = 6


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
    if key in ("VERY_HARD", "COM_VERY_HARD", "VERYHARD", "COM_VERYHARD"):
        return ComVeryHardBot()
    if key in ("HELL", "COM_HELL"):
        return ComHellBot()
    raise ValueError(
        f"Unknown built-in baseline bot '{level}'. "
        "Expected L0, L1, L1_SPAM_ATTACK, L1_SPAM_RANGED, L2, L3, VERY_HARD, or HELL."
    )
