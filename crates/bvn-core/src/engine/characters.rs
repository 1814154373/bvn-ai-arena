//! Character-specific controls layered onto the shared 21-action policy ABI.
//! The handbook confirms the mechanics, not the exact windows/angles/costs.
//! We derive those from the existing Arena move profiles; see docs/character-mechanics.md.
use super::*;
use crate::config::ProjectileSpec;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CharacterState {
    // Signed steering time during the current arrow's startup, reset on every cast.
    aim_ticks: i32,
    // Only Sasuke's melee super defers its cost to the first accepted contact of this cast.
    deferred: Option<(u64, f32)>,
}

impl MatchEngine {
    pub(super) fn character_cast_cost(&mut self, i: usize, m: usize, cost: f32) -> f32 {
        let cast = self.fighters[i].cast_id;
        let defers = self.fighter_cfgs[i].config.id == "sasuke"
            && self.fighter_cfgs[i].moves[m].spec.id == "bisha_super";
        self.character[i].aim_ticks = 0;
        self.character[i].deferred = if defers { Some((cast, cost)) } else { None };
        if defers {
            0.0
        } else {
            cost
        }
    }

    pub(super) fn character_contact(&mut self, i: usize, _move_idx: usize, cast: u64) {
        if let Some((pending, cost)) = self.character[i].deferred {
            if pending == cast {
                self.fighters[i].qi = (self.fighters[i].qi - cost).max(0.0);
                self.character[i].deferred = None;
            }
        }
    }

    pub(super) fn character_move(&self, i: usize) -> Option<&crate::config::MoveSpec> {
        if self.fighters[i].state != FighterStateKind::Attack {
            return None;
        }
        let m = self.fighters[i].current_move_idx?;
        Some(&self.fighter_cfgs[i].moves[m].spec)
    }

    // A chosen direction applies only while aiming, never to the opponent, and never auto-aims.
    fn can_steer_arrow(&self, i: usize, sf: u32) -> bool {
        if self.fighter_cfgs[i].config.id != "uryuu" {
            return false;
        }
        self.character_move(i).is_some_and(|m| {
            m.air_only
                && !m.projectiles.is_empty()
                && m.projectiles.iter().any(|p| sf <= p.spawn_frame)
        })
    }

    pub(super) fn character_velocity(&self, i: usize, ps: &ProjectileSpec) -> (f32, f32) {
        if self.fighter_cfgs[i].config.id != "uryuu" || self.character[i].aim_ticks == 0 {
            return (ps.vx, ps.vy);
        }
        let Some(m) = self.character_move(i) else {
            return (ps.vx, ps.vy);
        };
        if !m.air_only {
            return (ps.vx, ps.vy);
        }
        let scale = ps.vx.hypot(ps.vy);
        let base = ps.vy.atan2(ps.vx);
        // Existing Uryuu upward arrow sets the angular reach, not invented original-game degrees.
        let up = self.fighter_cfgs[i]
            .move_idx("skill_up")
            .and_then(|n| self.fighter_cfgs[i].moves[n].spec.projectiles.first())
            .map(|p| p.vy.atan2(p.vx).abs())
            .unwrap_or_else(|| base.abs().max(0.75));
        let t =
            (self.character[i].aim_ticks as f32 / ps.spawn_frame.max(1) as f32).clamp(-1.0, 1.0);
        let target = if t < 0.0 { -up } else { up };
        let angle = base + (target - base) * t.abs();
        (scale * angle.cos(), scale * angle.sin())
    }

    // A deliberate re-tap, NOT a held J, on the late part of the data-defined cancel window.
    fn sasuke_tap_branch(&self, i: usize, sf: u32) -> Option<usize> {
        if self.fighter_cfgs[i].config.id != "sasuke" {
            return None;
        }
        let m = self.character_move(i)?;
        if !matches!(m.id.as_str(), "attack_2" | "z_attack_4")
            || sf < m.startup + m.active
            || sf < m.cancel_window[0]
            || sf > m.cancel_window[1]
        {
            return None;
        }
        self.fighter_cfgs[i]
            .move_idx("ranged")
            .filter(|&n| self.can_pay_move_cost(i, n))
    }

    fn sasuke_fourth(&self, i: usize, sf: u32) -> Option<usize> {
        if self.fighter_cfgs[i].config.id != "sasuke" {
            return None;
        }
        let m = self.character_move(i)?;
        if m.id != "attack_3"
            || sf < m.cancel_window[0]
            || sf > m.cancel_window[1]
            || !(self.fighters[i].move_has_hit || self.fighters[i].move_was_blocked)
        {
            return None;
        }
        self.fighter_cfgs[i]
            .move_idx("z_attack_4")
            .filter(|&n| self.can_pay_move_cost(i, n))
    }

    // Free stance cancel in physical normal/skill recovery (not super/throw/another counter).
    fn sasuke_stance(&self, i: usize, sf: u32) -> Option<usize> {
        if self.fighter_cfgs[i].config.id != "sasuke" {
            return None;
        }
        let m = self.character_move(i)?;
        if !matches!(
            m.id.as_str(),
            "attack_1"
                | "attack_2"
                | "attack_3"
                | "z_attack_4"
                | "skill_down"
                | "skill_up"
                | "ranged"
                | "skill_special_up"
                | "bisha"
        ) || sf < m.startup + m.active
            || sf >= m.total_frames
        {
            return None;
        }
        self.fighter_cfgs[i]
            .move_idx("skill_special_down")
            .filter(|&n| self.can_pay_move_cost(i, n))
    }

    fn sasuke_force_counter(&self, i: usize, sf: u32) -> Option<usize> {
        if self.fighter_cfgs[i].config.id != "sasuke" {
            return None;
        }
        let m = self.character_move(i)?;
        if m.id != "skill_special_down"
            || sf < m.counter_frames[0]
            || sf > m.counter_frames[1]
            || self.fighters[i].qi < self.rules.bisha_qi_cost
        {
            return None;
        }
        self.fighter_cfgs[i].move_idx(m.counter_followup.as_ref()?)
    }

    pub(super) fn character_input_mask(&self, i: usize, mask: &mut [bool; NUM_ACTIONS]) {
        let sf = self.fighters[i].state_frame + 1;
        let prev = self.fighters[i].last_action;
        if self.can_steer_arrow(i, sf) {
            mask[Action::Jump as usize] = true;
            mask[Action::JumpDown as usize] = true;
        }
        if self.sasuke_fourth(i, sf).is_some()
            || (prev != Action::Attack as u8 && self.sasuke_tap_branch(i, sf).is_some())
        {
            mask[Action::Attack as usize] = true;
        }
        if self.sasuke_stance(i, sf).is_some()
            || (prev != Action::SkillSpecialDown as u8
                && self.sasuke_force_counter(i, sf).is_some())
        {
            mask[Action::SkillSpecialDown as usize] = true;
        }
    }

    pub(super) fn character_action(&mut self, i: usize, act: Action, prev: Action) -> bool {
        let sf = self.fighters[i].state_frame;
        if self.can_steer_arrow(i, sf) {
            let step = match act {
                Action::Jump => 1,
                Action::JumpDown => -1,
                _ => 0,
            };
            self.character[i].aim_ticks += step;
        }
        if self.fighter_cfgs[i].config.id != "sasuke" {
            return false;
        }
        let fresh = prev != act;
        if act == Action::Attack {
            if fresh {
                if let Some(n) = self.sasuke_tap_branch(i, sf) {
                    self.enter_move(i, n);

                    return true;
                }
            }
            if let Some(n) = self.sasuke_fourth(i, sf) {
                self.enter_move(i, n);
                return true;
            }
        }
        if act == Action::SkillSpecialDown {
            if fresh {
                if let Some(n) = self.sasuke_force_counter(i, sf) {
                    self.fighters[i].qi -= self.rules.bisha_qi_cost;
                    self.enter_move(i, n);

                    return true;
                }
            }
            if let Some(n) = self.sasuke_stance(i, sf) {
                self.enter_move(i, n);
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn fixture(fighter: &str, gap: f32) -> MatchEngine {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bundle = GameDataBundle::load_from_dir(&root).unwrap();
        bundle.rules.spawn_jitter_x = 0.0;
        bundle.rules.initial_qi = bundle.rules.max_qi;
        bundle.map.spawn_p1_x = 600.0 - gap * 0.5;
        bundle.map.spawn_p2_x = 600.0 + gap * 0.5;
        MatchEngine::new(&bundle, fighter, "ichigo", 0, None, false, true).unwrap()
    }

    fn tap(e: &mut MatchEngine, a: Action) {
        e.step(a as u8, 0);
    }
    fn mov(e: &MatchEngine) -> Option<&str> {
        e.fighters[0]
            .current_move_idx
            .map(|n| e.fighter_cfgs[0].moves[n].spec.id.as_str())
    }

    #[test]
    fn sasuke_whiff_is_free_but_contact_costs_once_even_after_cast_end() {
        let mut far = fixture("sasuke", 850.0);
        tap(&mut far, Action::BishaSuper);
        assert_eq!(mov(&far), Some("bisha_super"));
        for _ in 0..60 {
            tap(&mut far, Action::Noop);
        }
        assert_eq!(far.fighters[0].qi, 300.0);
        let mut near = fixture("sasuke", 80.);
        tap(&mut near, Action::BishaSuper);
        while near.fighters[0].hits_landed == 0 && near.frame < 48 {
            tap(&mut near, Action::Noop);
        }
        assert!(near.fighters[0].hits_landed > 0);
        assert_eq!(near.fighters[0].qi, 0.0);
        // Give the caster a small amount between multi-hits to detect duplicate collection.
        near.fighters[0].qi = 35.0;
        for _ in 0..55 {
            tap(&mut near, Action::Noop);
        }
        assert_eq!(near.fighters[0].qi, 35.0);
        let mut other = fixture("ichigo", 850.);
        tap(&mut other, Action::BishaSuper);
        assert_eq!(other.fighters[0].qi, 0.0);
    }

    #[test]
    fn forced_counter_is_a_retap_not_a_held_stance() {
        let mut e = fixture("sasuke", 700.);
        for _ in 0..6 {
            tap(&mut e, Action::SkillSpecialDown);
        }
        assert_eq!(mov(&e), Some("skill_special_down"));
        assert_eq!(e.fighters[0].qi, 300.);
        tap(&mut e, Action::Noop);
        assert!(e.action_mask_for(0)[Action::SkillSpecialDown as usize]);
        tap(&mut e, Action::SkillSpecialDown);
        assert_eq!(mov(&e), Some("counter_chidori"));
        assert_eq!(e.fighters[0].qi, 200.);
    }

    #[test]
    fn arrow_launch_respects_input_and_initial_speed() {
        fn arrow(action: Action, aim: Action) -> (f32, f32) {
            let mut e = fixture("uryuu", 650.);
            tap(&mut e, Action::Jump);
            tap(&mut e, action);
            assert!(e.action_mask_for(0)[Action::Jump as usize]);
            assert!(e.action_mask_for(0)[Action::JumpDown as usize]);
            for _ in 0..13 {
                tap(&mut e, aim);
                if let Some(p) = e.projectiles.first() {
                    return (p.vx, p.vy);
                }
            }
            panic!("no arrow launched by {action:?}");
        }
        for a in [Action::Attack, Action::Ranged, Action::Bisha] {
            let up = arrow(a, Action::Jump);
            let down = arrow(a, Action::JumpDown);
            let neutral = arrow(a, Action::Noop);
            assert!(up.1 > 0. && down.1 < 0. && up.0 > 0. && down.0 > 0.);
            assert!((up.0.hypot(up.1) - neutral.0.hypot(neutral.1)).abs() < 0.001);
            assert!((down.0.hypot(down.1) - neutral.0.hypot(neutral.1)).abs() < 0.001);
        }
    }

    // Drive an actual J sequence frame by frame, choosing the early window for chaining
    // and the late re-tap for the fireball. No internal fighter state manipulation.
    #[test]
    fn sasuke_can_reach_either_fireball_branch_by_timed_j_inputs() {
        for wanted in ["attack_2", "z_attack_4"] {
            let mut e = fixture("sasuke", 55.);
            // Start close to the right wall so true combo contact remains in range.
            e.map.spawn_p1_x = e.map.width - 120.;
            e.map.spawn_p2_x = e.map.width - 65.;
            e.reset(0);
            let mut seen_fourth = false;
            for _ in 0..120 {
                let current = mov(&e);
                seen_fourth |= current == Some("z_attack_4");
                if current == Some("ranged") {
                    break;
                }
                let next_sf = e.fighters[0].state_frame + 1;
                let input = if current == Some(wanted) {
                    let m = e.character_move(0).unwrap();
                    if next_sf >= m.startup + m.active
                        && e.action_mask_for(0)[Action::Attack as usize]
                    {
                        Action::Attack
                    } else {
                        Action::Noop
                    }
                } else if (current.is_some() || e.frame == 0)
                    && e.action_mask_for(0)[Action::Attack as usize]
                {
                    Action::Attack
                } else {
                    Action::Noop
                };
                tap(&mut e, input);
            }
            assert_eq!(mov(&e), Some("ranged"), "tap failed on {wanted}");
            assert_eq!(seen_fourth, wanted == "z_attack_4");
        }
    }

    #[test]
    fn sasuke_whiffed_sword_can_recover_into_counter_stance() {
        let mut e = fixture("sasuke", 800.);
        tap(&mut e, Action::Attack);
        let mut recovered = false;
        for _ in 0..14 {
            if e.action_mask_for(0)[Action::SkillSpecialDown as usize] {
                tap(&mut e, Action::SkillSpecialDown);
                recovered = mov(&e) == Some("skill_special_down");
                break;
            }
            tap(&mut e, Action::Noop);
        }
        assert!(recovered);
    }
}
