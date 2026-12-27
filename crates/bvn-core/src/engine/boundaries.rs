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
    e.fighters[0].qi = 100.;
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
    e.fighters[0].state = Idle;
    e.fighters[0].on_ground = true;
    e.spend_stamina(0, 21.);
    assert!(e.fighters[0].stamina_overload);
    assert_eq!(e.fighters[0].stamina_delay, e.rules.stamina_overload_delay_frames);
    // Real 3.8.8.6 measured: overload pauses stamina recovery for 96 frames before resuming.
    for _ in 0..96 {
        e.update_stamina_regen(0);
        assert_eq!(e.fighters[0].stamina, 0.);
    }
    e.update_stamina_regen(0);
    assert!((e.fighters[0].stamina - e.rules.stamina_regen_overload).abs() < 0.001);
    // Grounded knockdown still clears delay immediately; airborne knockdown does not.
    e.spend_stamina(0, 50.);
    e.protected_knockdown(0);
    e.fighters[0].on_ground = false;
    e.update_stamina_regen(0);
    assert_eq!(e.fighters[0].stamina, 0.);
    e.fighters[0].on_ground = true;
    e.update_stamina_regen(0);
    assert!((e.fighters[0].stamina - e.rules.stamina_regen_overload).abs() < 0.001);
    e.fighters[0].stamina = 29.8;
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
        for _ in 0..23 { e.step(0, 0); }
        assert_eq!((e.fighters[i].x - x) * dir, 88.);
    }
}

#[test]
fn launch_airfly_is_juggleable_bounces_opens_fast_wakeup_and_lies_invulnerably() {
    let mut e = fixture();
    e.fighters[0].qi = 200.;
    // Launch P2 with ichigo's skill_special_up (HurtType::Launch)
    let launch_idx = e.fighter_cfgs[0].move_idx("skill_special_up").unwrap();
    e.enter_move(0, launch_idx);
    let mut hit_airfly = false;
    for _ in 0..20 {
        e.step(0, 0);
        if e.fighters[1].state == FighterStateKind::Knockdown
            && e.fighters[1].knockdown_phase == KnockdownPhase::AirFly
            && !e.fighters[1].knockdown_protected
        {
            hit_airfly = true;
            break;
        }
    }
    assert!(hit_airfly, "launch move should enter juggleable AirFly");
    let hp_after_launch = e.fighters[1].hp;
    let hits_after_launch = e.fighters[1].combo_hits_taken;

    // Wait for be_hit_gap to expire and juggle with bisha_up while P2 is airborne in AirFly
    for _ in 0..4 {
        e.step(0, 0);
    }
    e.fighters[0].x = e.fighters[1].x - 36.;
    e.fighters[0].y = e.fighters[1].y;
    let jug_idx = e.fighter_cfgs[0].move_idx("bisha_up").unwrap();
    e.enter_move(0, jug_idx);
    for _ in 0..40 {
        e.step(0, 0);
    }
    assert!(
        e.fighters[1].hp < hp_after_launch,
        "airborne AirFly target must accept juggle follow-up damage"
    );
    assert!(
        e.fighters[1].combo_hits_taken > hits_after_launch,
        "juggle must extend combo count"
    );

    // Separate test: normal Launch landing emits floor_bounce, opens fast_wakeup_window, and transitions to invulnerable Lie
    let mut b = fixture();
    b.fighters[1].state = FighterStateKind::Knockdown;
    b.fighters[1].knockdown_phase = KnockdownPhase::AirFly;
    b.fighters[1].on_ground = false;
    b.fighters[1].y = 12.;
    b.fighters[1].vy = -6.0; // below heavy_down_vy_threshold (16.5)
    b.fighters[1].hurt_y_max = 40.;
    let mut saw_bounce = false;
    let mut saw_lie = false;
    for _ in 0..80 {
        b.step(0, 0);
        if b.replay_frames.last().unwrap().events.iter().any(|ev| ev == "p2_floor_bounce") {
            saw_bounce = true;
            assert!(b.fighters[1].fast_wakeup_window > 0);
        }
        if b.fighters[1].state == FighterStateKind::Knockdown
            && b.fighters[1].knockdown_phase == KnockdownPhase::Lie
        {
            saw_lie = true;
            assert!(!b.fighters[1].can_receive_hit(), "grounded Lie must reject hits");
            break;
        }
    }
    assert!(saw_bounce && saw_lie, "expected AirFly -> floor_bounce -> invulnerable Lie");

    // Pressing Dash during bounce fast_wakeup_window triggers p2_fast_wakeup
    let mut fw = fixture();
    fw.fighters[1].state = FighterStateKind::Knockdown;
    fw.fighters[1].knockdown_phase = KnockdownPhase::AirFly;
    fw.fighters[1].on_ground = false;
    fw.fighters[1].y = 6.;
    fw.fighters[1].vy = -6.0;
    let mut woke = false;
    for _ in 0..20 {
        fw.step(0, Action::Dash as u8);
        if fw.replay_frames.last().unwrap().events.iter().any(|ev| ev == "p2_fast_wakeup") {
            woke = true;
            break;
        }
    }
    assert!(woke, "normal bounce should allow fast wakeup");
}

#[test]
fn heavy_slam_skips_bounce_and_blocks_fast_wakeup() {
    let mut e = fixture();
    // Apply a real heavy-downward Launch hit (knockback_y < heavy_down_vy_threshold = -8.0)
    let idx = e.fighter_cfgs[0].move_idx("air_attack").unwrap();
    let spec = &mut e.fighter_cfgs[0].moves[idx].spec;
    spec.is_knockdown = true;
    spec.hurt_type = Some(HurtType::Launch);
    spec.knockback_y = -12.0;
    e.fighters[1].on_ground = false;
    e.fighters[1].y = 48.;
    e.fighters[0].on_ground = false;
    e.fighters[0].y = 48.;
    e.enter_move(0, idx);
    e.fighters[0].state_frame = e.fighter_cfgs[0].moves[idx].spec.startup - 1;
    let mut saw_slam = false;
    let mut saw_bounce = false;
    let mut saw_fast_wake = false;
    for _ in 0..45 {
        let p2_act = if e.fighters[1].state == FighterStateKind::Knockdown {
            Action::Dash as u8
        } else {
            0
        };
        e.step(0, p2_act);
        let evs = &e.replay_frames.last().unwrap().events;
        if evs.iter().any(|ev| ev == "p2_heavy_slam") {
            saw_slam = true;
            assert!(e.fighters[1].is_heavy_down);
            assert_eq!(e.fighters[1].fast_wakeup_window, 0);
            assert_eq!(e.fighters[1].knockdown_phase, KnockdownPhase::Lie);
        }
        if evs.iter().any(|ev| ev == "p2_floor_bounce") {
            saw_bounce = true;
        }
        if evs.iter().any(|ev| ev == "p2_fast_wakeup") {
            saw_fast_wake = true;
        }
    }
    assert!(saw_slam, "heavy downward launch hit should trigger heavy_slam");
    assert!(!saw_bounce, "heavy_slam must skip floor bounce");
    assert!(!saw_fast_wake, "heavy_slam must disable fast wakeup");
}

#[test]
fn direct_down_is_unjuggleable_immediately_and_allows_throw_fast_wakeup() {
    // 1. Real 3.8.8.6 throw (D+J 摔1) deals 50 dmg with 60f Hitstun (hurtType=0, no knockdown)
    let mut t = fixture();
    t.fighters[0].x = 550.;
    t.fighters[1].x = 595.;
    let throw_idx = t.fighter_cfgs[0].move_idx("throw").unwrap();
    let hp0 = t.fighters[1].hp;
    t.enter_move(0, throw_idx);
    for _ in 0..42 {
        t.step(0, 0);
    }
    assert_eq!(t.fighters[1].state, FighterStateKind::Hitstun);
    assert!((hp0 - t.fighters[1].hp - 50.0).abs() < 0.05);

    // 2. HurtType::DirectDown enters immediate unjuggleable Lie while allowing normal fast wakeup
    let mut e = fixture();
    e.fighters[0].x = 550.;
    e.fighters[1].x = 595.;
    let idx = e.fighter_cfgs[0].move_idx("throw").unwrap();
    e.fighter_cfgs[0].moves[idx].spec.is_knockdown = true;
    e.fighter_cfgs[0].moves[idx].spec.hurt_type = Some(HurtType::DirectDown);
    e.enter_move(0, idx);
    let mut hit = false;
    for _ in 0..48 {
        e.step(0, 0);
        if e.fighters[1].state == FighterStateKind::Knockdown {
            hit = true;
            assert_eq!(e.fighters[1].knockdown_phase, KnockdownPhase::Lie);
            assert!(!e.fighters[1].can_receive_hit());
            break;
        }
    }
    assert!(hit, "DirectDown move should cause immediate Lie");
    let mut woke = false;
    for _ in 0..35 {
        e.step(0, Action::Dash as u8);
        if e.replay_frames.last().unwrap().events.iter().any(|ev| ev == "p2_fast_wakeup") {
            woke = true;
            break;
        }
    }
    assert!(woke, "normal DirectDown must still permit fast wakeup");
}

#[test]
fn multihit_bisha_projectiles_and_melee_deliver_all_hits_without_early_knockdown() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut bundle = GameDataBundle::load_from_dir(&data).unwrap();
    bundle.rules.spawn_jitter_x = 0.;

    // Exact BVN Sports 3.8.8.6 measured hit counts & total damages across all 4 fighters
    let cases: &[(&str, &str, f32, u32, f32)] = &[
        ("ichigo", "bisha", 150., 3, 350.),
        ("ichigo", "bisha_up", 65., 1, 300.),
        ("ichigo", "bisha_super", 120., 1, 550.),
        ("naruto", "bisha", 70., 9, 320.),
        ("naruto", "bisha_up", 65., 6, 140.),
        ("naruto", "bisha_super", 80., 13, 560.),
        ("sasuke", "bisha", 75., 1, 350.),
        ("sasuke", "bisha_up", 65., 6, 270.),
        ("sasuke", "bisha_super", 90., 10, 600.),
        ("uryuu", "bisha", 180., 1, 300.),
        ("uryuu", "bisha_super", 180., 5, 550.),
    ];
    for &(fid, move_name, gap, expected_hits, expected_dmg) in cases {
        bundle.map.spawn_p1_x = 450.;
        bundle.map.spawn_p2_x = 450. + gap;
        let mut e = MatchEngine::new(&bundle, fid, "naruto", 0, None, false, true).unwrap();
        e.fighters[0].qi = 300.;
        let hp_start = e.fighters[1].hp;
        let idx = e.fighter_cfgs[0].move_idx(move_name).unwrap();
        e.enter_move(0, idx);
        let mut hp_drops = 0u32;
        let mut prev_hp = hp_start;
        let mut knocked_on_first = false;
        for _ in 0..100 {
            e.step(0, 0);
            if e.fighters[1].hp < prev_hp - 1e-4 {
                hp_drops += 1;
                prev_hp = e.fighters[1].hp;
                if expected_hits > 1 && hp_drops == 1 && e.fighters[1].state == FighterStateKind::Knockdown {
                    knocked_on_first = true;
                }
            }
        }
        let total_dmg = hp_start - e.fighters[1].hp;
        assert!(
            !knocked_on_first,
            "{fid} {move_name} at gap={gap} knocked down on hit 1!"
        );
        assert_eq!(
            hp_drops, expected_hits,
            "{fid} {move_name} at gap={gap} landed {hp_drops} hits (expected {expected_hits})"
        );
        assert!(
            (total_dmg - expected_dmg).abs() < 0.5,
            "{fid} {move_name} dealt {total_dmg} (expected {expected_dmg})"
        );
    }

    // Sasuke air_bisha (6 hits = 270) must NOT abort active multi-hit frames upon ground landing
    bundle.map.spawn_p1_x = 520.;
    bundle.map.spawn_p2_x = 585.;
    let mut e = MatchEngine::new(&bundle, "sasuke", "ichigo", 0, None, false, true).unwrap();
    e.fighters[0].qi = 200.;
    e.fighters[0].on_ground = false;
    e.fighters[0].y = 45.;
    let hp_start = e.fighters[1].hp;
    let idx = e.fighter_cfgs[0].move_idx("air_bisha").unwrap();
    e.enter_move(0, idx);
    let mut hp_drops = 0u32;
    let mut prev_hp = hp_start;
    for _ in 0..90 {
        e.step(0, 0);
        if e.fighters[1].hp < prev_hp - 1e-4 {
            hp_drops += 1;
            prev_hp = e.fighters[1].hp;
        }
    }
    assert_eq!(hp_drops, 6, "sasuke air_bisha should land all 6 hits");
    assert!((hp_start - e.fighters[1].hp - 270.0).abs() < 0.5);
}

#[test]
fn corner_reverse_pushback_separates_close_melee_attacker_from_wall() {
    let mut e = fixture();
    let wall_x = e.map.width - 24.;
    e.fighters[1].x = wall_x;
    e.fighters[0].x = wall_x - 42.;
    let start_x0 = e.fighters[0].x;
    let idx = e.fighter_cfgs[0].move_idx("attack_1").unwrap();
    e.enter_move(0, idx);
    for _ in 0..12 {
        e.step(0, 0);
    }
    assert!(
        e.fighters[0].x < start_x0 - 1.0,
        "close corner melee should push attacker away from wall (start={start_x0}, end={})",
        e.fighters[0].x
    );
}

#[test]
fn guard_chip_break_drain_and_anti_guard_follow_37_rules() {
    // 1. Normal guard takes 5% chip damage, never lethal
    let mut e = fixture();
    let hp0 = e.fighters[1].hp;
    e.fighters[1].state = FighterStateKind::Guard;
    e.fighters[1].state_frame = 4;
    let idx = e.fighter_cfgs[0].move_idx("attack_1").unwrap();
    let dmg = e.fighter_cfgs[0].moves[idx].spec.damage;
    e.enter_move(0, idx);
    e.fighters[0].state_frame = e.fighter_cfgs[0].moves[idx].spec.startup - 1;
    e.step(0, Action::Guard as u8);
    assert_eq!(e.stats().p2_blocks, 1);
    assert!((hp0 - e.fighters[1].hp - dmg * e.rules.guard_chip_rate).abs() < 0.05);

    // Chip lethality respects guard_chip_lethal (true by default in 3.7, false keeps 1 HP)
    for is_lethal in [true, false] {
        let mut chip = fixture();
        chip.rules.guard_chip_lethal = is_lethal;
        chip.fighters[1].hp = 1.0;
        chip.fighters[1].state = FighterStateKind::Guard;
        chip.fighters[1].state_frame = 4;
        chip.enter_move(0, idx);
        chip.fighters[0].state_frame = chip.fighter_cfgs[0].moves[idx].spec.startup - 1;
        chip.step(0, Action::Guard as u8);
        if is_lethal {
            assert_eq!(chip.fighters[1].hp, 0.0, "guard_chip_lethal=true should allow chip KO");
        } else {
            assert!(chip.fighters[1].hp >= 1.0, "guard_chip_lethal=false must keep 1 HP");
        }
    }

    // 2. anti_guard doubles stamina drain vs normal guard
    let mut normal = fixture();
    let mut anti = fixture();
    for g in [&mut normal, &mut anti] {
        g.fighters[1].state = FighterStateKind::Guard;
        g.fighters[1].state_frame = 4;
        g.enter_move(0, idx);
        g.fighters[0].state_frame = g.fighter_cfgs[0].moves[idx].spec.startup - 1;
    }
    anti.fighter_cfgs[0].moves[idx].spec.anti_guard = true;
    normal.step(0, Action::Guard as u8);
    anti.step(0, Action::Guard as u8);
    let drain_normal = 100. - normal.fighters[1].stamina;
    let drain_anti = 100. - anti.fighters[1].stamina;
    assert!((drain_anti - drain_normal * 2.0).abs() < 0.2, "anti_guard should 2x guard drain");

    // 3. Real 3.8.8.6 isBreakDef & exact-zero guard boundary:
    //    - Full 100 stamina holds in Blockstun with 10 stamina left + 5% chip;
    //    - Exact zero (stamina == def_energy, e.g. 90 == 90 or 50 == 50 on Ichigo S+I) STILL holds with 5% chip;
    //    - Strictly insufficient stamina (stamina < def_energy, e.g. 85 < 90 or 44 < 50) breaks into GuardBreak (10% dmg + 96f overload)!
    let mut hold_brk = fixture();
    let hp_hb = hold_brk.fighters[1].hp;
    hold_brk.fighters[1].state = FighterStateKind::Guard;
    hold_brk.fighters[1].state_frame = 4;
    hold_brk.fighter_cfgs[0].moves[idx].spec.breaks_guard = true;
    hold_brk.enter_move(0, idx);
    hold_brk.fighters[0].state_frame = hold_brk.fighter_cfgs[0].moves[idx].spec.startup - 1;
    hold_brk.step(0, Action::Guard as u8);
    assert_eq!(hold_brk.fighters[1].state, FighterStateKind::Blockstun);
    assert!((hold_brk.fighters[1].stamina - 10.0).abs() < 0.2);
    assert!((hp_hb - hold_brk.fighters[1].hp - dmg * hold_brk.rules.guard_chip_rate).abs() < 0.05);
    // Blocked contact uses exact 3.8.8.6 qi formulas: attacker 40*0.17=6.8, defender 40*0.08=3.2
    assert!((hold_brk.fighters[0].qi - 6.8).abs() < 0.05);
    assert!((hold_brk.fighters[1].qi - 3.2).abs() < 0.05);

    let mut exact_zero = fixture();
    let hp_ez = exact_zero.fighters[1].hp;
    exact_zero.fighters[1].state = FighterStateKind::Guard;
    exact_zero.fighters[1].state_frame = 4;
    exact_zero.fighters[1].stamina = 90.0;
    exact_zero.fighter_cfgs[0].moves[idx].spec.breaks_guard = true;
    exact_zero.enter_move(0, idx);
    exact_zero.fighters[0].state_frame = exact_zero.fighter_cfgs[0].moves[idx].spec.startup - 1;
    exact_zero.step(0, Action::Guard as u8);
    assert_eq!(exact_zero.fighters[1].state, FighterStateKind::Blockstun);
    assert_eq!(exact_zero.fighters[1].stamina, 0.0);
    assert!(!exact_zero.fighters[1].stamina_overload);
    assert!((hp_ez - exact_zero.fighters[1].hp - dmg * exact_zero.rules.guard_chip_rate).abs() < 0.05);

    let mut brk = fixture();
    let hp_b = brk.fighters[1].hp;
    brk.fighters[1].state = FighterStateKind::Guard;
    brk.fighters[1].state_frame = 4;
    brk.fighters[1].stamina = 85.0;
    brk.fighter_cfgs[0].moves[idx].spec.breaks_guard = true;
    brk.enter_move(0, idx);
    brk.fighters[0].state_frame = brk.fighter_cfgs[0].moves[idx].spec.startup - 1;
    brk.step(0, Action::Guard as u8);
    assert_eq!(brk.fighters[1].state, FighterStateKind::GuardBreak);
    assert!((hp_b - brk.fighters[1].hp - dmg * brk.rules.guard_break_damage_rate).abs() < 0.05);
    assert!(brk.fighters[1].stamina <= 0.5);
    assert!(brk.fighters[1].stamina_overload);
    assert_eq!(brk.fighters[1].stamina_delay, brk.rules.stamina_overload_delay_frames - 1);

    // 4. Real 3.8.8.6 defender qi cap: single 550-damage super hit grants min(550*0.08, 20.0) == 20.0 qi!
    let mut cap_e = fixture();
    cap_e.fighters[0].qi = 300.0;
    let sup_idx = cap_e.fighter_cfgs[0].move_idx("bisha_super").unwrap();
    cap_e.enter_move(0, sup_idx);
    for _ in 0..45 {
        cap_e.step(0, 0);
    }
    assert!((cap_e.fighters[1].qi - 20.0).abs() < 0.05, "550-dmg super must cap defender qi gain at 20.0");
    assert_eq!(cap_e.fighters[0].qi, 0.0, "super must grant 0 attacker qi");
}

#[test]
fn steel_and_super_steel_armor_damage_reduction_and_break_rules() {
    let mut e = fixture();
    let atk_idx = e.fighter_cfgs[0].move_idx("attack_1").unwrap();
    let dmg = e.fighter_cfgs[0].moves[atk_idx].spec.damage;

    // Normal steel armor takes 0.5x damage and does not flinch on normal hit
    let def_idx = e.fighter_cfgs[1].move_idx("skill_up").unwrap();
    e.fighter_cfgs[1].moves[def_idx].spec.super_armor_frames = [0, 20];
    e.enter_move(1, def_idx);
    e.enter_move(0, atk_idx);
    e.fighters[0].state_frame = e.fighter_cfgs[0].moves[atk_idx].spec.startup - 1;
    let hp0 = e.fighters[1].hp;
    e.step(0, 0);
    assert_eq!(e.fighters[1].state, FighterStateKind::Attack, "steel armor resists normal hit");
    assert!((hp0 - e.fighters[1].hp - dmg * e.rules.steel_armor_damage_rate).abs() < 0.05);

    // Super steel armor takes 0.2x damage and resists even non-throw breaks_guard
    let mut s = fixture();
    s.enter_move(1, def_idx);
    s.fighters[1].super_armor_timer = 20;
    s.fighter_cfgs[0].moves[atk_idx].spec.breaks_guard = true;
    s.enter_move(0, atk_idx);
    s.fighters[0].state_frame = s.fighter_cfgs[0].moves[atk_idx].spec.startup - 1;
    let hp1 = s.fighters[1].hp;
    s.step(0, 0);
    assert_eq!(s.fighters[1].state, FighterStateKind::Attack, "super steel resists breaks_guard");
    assert!((hp1 - s.fighters[1].hp - dmg * s.rules.super_steel_armor_damage_rate).abs() < 0.05);
}

#[test]
fn bo3_reset_with_qi_preserves_clamped_meter_and_resets_round_state() {
    let mut e = fixture();
    e.fighters[0].hp = 420.0;
    e.fighters[1].hp = 0.0;
    e.fighters[0].stamina = 15.0;
    e.fighters[1].stamina = 0.0;
    e.fighters[1].stamina_overload = true;
    e.fighters[0].qi = 173.4;
    e.fighters[1].qi = 248.6;
    let carry = (e.stats().p1_qi, e.stats().p2_qi);

    let (o1, o2) = e.reset_with_qi(77, Some(carry.0), Some(carry.1));
    assert_eq!(e.fighters[0].hp, e.fighters[0].max_hp);
    assert_eq!(e.fighters[1].hp, e.fighters[1].max_hp);
    assert_eq!(e.fighters[0].stamina, e.rules.max_stamina);
    assert_eq!(e.fighters[1].stamina, e.rules.max_stamina);
    assert!(!e.fighters[1].stamina_overload);
    assert!((e.fighters[0].qi - 173.4).abs() < 1e-4);
    assert!((e.fighters[1].qi - 248.6).abs() < 1e-4);
    // Frame-0 observations (index 12 = self_qi_ratio) and replay snapshot immediately expose carried-over qi
    assert!((o1[12] * e.rules.max_qi - 173.4).abs() < 0.05);
    assert!((o2[12] * e.rules.max_qi - 248.6).abs() < 0.05);
    assert!((e.replay_frames[0].fighters[0].qi - 173.4).abs() < 1e-4);
    assert!((e.replay_frames[0].fighters[1].qi - 248.6).abs() < 1e-4);
    // Clamping rejects out-of-range values safely
    e.reset_with_qi(78, Some(-25.0), Some(999.0));
    assert_eq!(e.fighters[0].qi, 0.0);
    assert_eq!(e.fighters[1].qi, e.rules.max_qi);
}

#[test]
fn simultaneous_substitutions_use_pre_escape_positions_and_next_tick_mask() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let bundle = GameDataBundle::load_from_dir(&data).unwrap();
    let mut e = MatchEngine::new(&bundle, "naruto", "sasuke", 0, None, false, true).unwrap();
    for (i, f) in e.fighters.iter_mut().enumerate() {
        f.x = [400., 700.][i];
        f.facing = [1., -1.][i];
        f.state = FighterStateKind::Hitstun;
        f.stun_remaining = 10;
        f.qi = 100.;
        f.escape_cd = 1;
    }
    for i in 0..2 {
        assert!(e.action_mask_for(i)[Action::Escape as usize]);
    }
    e.step(18, 18);
    assert_eq!(e.fighters[0].x, 400. - e.rules.substitution_behind_dist);
    assert_eq!(e.fighters[1].x, 700. + e.rules.substitution_behind_dist);
    for f in &e.fighters {
        assert_eq!(f.stamina, 100.);
        assert_eq!(f.qi, 0.);
        assert_eq!(f.escape_cd, 0);
    }
}

#[test]
fn expiring_bounce_window_is_not_advertised() {
    let mut e = fixture();
    let f = &mut e.fighters[0];
    f.state = FighterStateKind::Knockdown;
    f.knockdown_phase = KnockdownPhase::Bounce;
    f.fast_wakeup_window = 1;
    assert!(!e.action_mask_for(0)[Action::Dash as usize]);
    e.fighters[0].fast_wakeup_window = 2;
    assert!(e.action_mask_for(0)[Action::Dash as usize]);
    e.step(6, 0);
    assert_eq!(e.fighters[0].state, FighterStateKind::Wakeup);
}
