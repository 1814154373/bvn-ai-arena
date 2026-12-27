//! Character-independent single-frame ordering regressions. Fixed local setups
//! intentionally isolate timing: these are not asserted to be native-game combos.
use super::*;
use std::path::Path;

fn fixture() -> MatchEngine {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut bundle = GameDataBundle::load_from_dir(&data).unwrap();
    bundle.rules.spawn_jitter_x = 0.;
    bundle.map.spawn_p1_x = 550.;
    bundle.map.spawn_p2_x = 605.;
    MatchEngine::new(&bundle, "ichigo", "sasuke", 0, None, false, true).unwrap()
}

#[test]
fn a_contact_on_the_final_stun_tick_is_still_a_continuation() {
    for contact in [false, true] {
        let mut e = fixture();
        e.fighters[1].state = FighterStateKind::Hitstun;
        e.fighters[1].stun_remaining = 1;
        e.fighters[1].combo_hits_taken = 1;
        if contact {
            let idx = e.fighter_cfgs[0].move_idx("attack_1").unwrap();
            e.enter_move(0, idx);
            e.fighters[0].state_frame = e.fighter_cfgs[0].moves[idx].spec.startup - 1;
        }
        e.step(0, 0);
        assert_eq!(e.fighters[1].knockdown_protected, !contact);
        assert_eq!(e.fighters[1].combo_hits_taken, if contact { 2 } else { 1 });
        assert_eq!(
            e.fighters[1].state,
            if contact {
                FighterStateKind::Hitstun
            } else {
                FighterStateKind::Knockdown
            }
        );
    }
}

#[test]
fn simultaneous_projectiles_can_only_trigger_one_counter_or_guard_break() {
    for counter in [false, true] {
        let mut e = fixture();
        let idx = e.fighter_cfgs[0].move_idx("ranged").unwrap();
        let ps = e.fighter_cfgs[0].moves[idx].spec.projectiles[0].clone();
        e.fighter_cfgs[0].moves[idx].spec.projectiles = vec![ps.clone(), ps.clone(), ps];
        e.enter_move(0, idx);
        e.fighters[0].state_frame =
            e.fighter_cfgs[0].moves[idx].spec.projectiles[0].spawn_frame - 1;
        let action = if counter {
            let m = e.fighter_cfgs[1].move_idx("skill_special_down").unwrap();
            e.enter_move(1, m);
            e.fighters[1].state_frame = e.fighter_cfgs[1].moves[m].spec.counter_frames[0] - 1;
            Action::Noop
        } else {
            e.fighters[1].state = FighterStateKind::Guard;
            e.fighters[1].state_frame = 5;
            e.fighters[1].stamina = 1.;
            Action::Guard
        };
        e.step(0, action as u8);
        if counter {
            assert_eq!(e.fighters[1].counters_triggered, 1);
            assert_eq!(e.fighters[1].cast_id, 2);
        } else {
            assert_eq!(e.fighters[0].guard_breaks_inflicted, 1);
            assert_eq!(e.fighters[1].state, FighterStateKind::GuardBreak);
        }
    }
}

#[test]
fn burst_cannot_reopen_protected_knockdown() {
    let mut e = fixture();
    let hp = e.fighters[1].hp;
    e.protected_knockdown(1);
    e.fighters[0].state = FighterStateKind::Hitstun;
    e.fighters[0].stun_remaining = 6;
    e.step(Action::Escape as u8, 0);
    assert_eq!(e.fighters[0].escapes_used, 1);
    assert!(e.fighters[1].knockdown_protected);
    assert_eq!(e.fighters[1].state, FighterStateKind::Knockdown);
    assert_eq!(e.fighters[1].hp, hp);
}

#[test]
fn low_air_movement_can_cross_from_behind_but_not_head_on() {
    for rear in [false, true] {
        let mut e = fixture();
        e.rules.gravity = 0.;
        e.fighters[0].state = FighterStateKind::Jump;
        e.fighters[0].on_ground = false;
        e.fighters[0].y = 15.;
        e.fighters[1].facing = if rear { 1. } else { -1. };
        for _ in 0..24 {
            e.step(Action::MoveRight as u8, 0);
        }
        assert_eq!(e.fighters[0].x > e.fighters[1].x, rear);
    }
}

#[test]
fn recovery_rates_delay_and_overload_are_state_dependent() {
    use FighterStateKind::*;
    let mut e = fixture();
    e.spend_stamina(0, 80.);
    assert!(!e.fighters[0].stamina_overload);
    for _ in 0..48 {
        e.update_stamina_regen(0);
        assert_eq!(e.fighters[0].stamina, 20.);
    }
    for (state, rate) in [(Idle, 1.), (Guard, 0.4), (Attack, 0.55), (Wakeup, 1.), (Jump, 0.)] {
        let f = &mut e.fighters[0];
        f.state = state;
        f.on_ground = state != Jump;
        f.stamina = 20.;
        e.update_stamina_regen(0);
        assert!((e.fighters[0].stamina - 20. - rate).abs() < 0.001);
    }
    e.spend_stamina(0, 21.);
    e.protected_knockdown(0);
    e.update_stamina_regen(0);
    assert_eq!(e.fighters[0].stamina, 0.);
    e.fighters[0].on_ground = true;
    e.update_stamina_regen(0);
    assert_eq!(e.fighters[0].stamina, 0.3);
    e.fighters[0].stamina = 29.9;
    e.update_stamina_regen(0);
    assert!(!e.fighters[0].stamina_overload);
}

#[test]
fn ordinary_down_and_rise_reject_contacts_even_without_invulnerability_timer() {
    for state in [FighterStateKind::Knockdown, FighterStateKind::Wakeup] {
        for name in ["throw", "attack_1", "ranged"] {
            let mut e = fixture();
            let idx = e.fighter_cfgs[0].move_idx(name).unwrap();
            e.enter_move(0, idx);
            let spec = &e.fighter_cfgs[0].moves[idx].spec;
            e.fighters[0].state_frame = if name == "ranged" {
                spec.projectiles[0].spawn_frame - 1
            } else {
                spec.startup - 1
            };
            let hp = e.fighters[1].hp;
            e.fighters[1].state = state;
            e.step(0, 0);
            assert_eq!(e.fighters[1].hp, hp);
            assert_eq!(e.fighters[1].state, state);
        }
    }
}

#[test]
fn live_idle_turn_and_corner_lunge_respect_side() {
    for i in 0..2 {
        let mut e = fixture();
        let dir = if i == 0 { 1. } else { -1. };
        e.rules.auto_direct = true;
        e.fighters[i].facing = -dir;
        e.step(0, 0);
        assert_eq!(e.fighters[i].facing, dir);
        let x = if i == 0 { 55. } else { e.map.width - 55. };
        e.fighters[i].x = x;
        e.fighters[i].facing = -dir;
        e.trigger_ghost_step(i, Action::GhostDown, e.fighters[1-i].x, &mut vec![]);
        assert!((e.fighters[i].x - x) * dir > 100.);
    }
}
