//! Regressions against player-observable combat, not original-game frame timings.
use super::*;
use std::path::Path;

fn arena(first: &str, second: &str) -> MatchEngine {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let bundle = GameDataBundle::load_from_dir(&root).unwrap();
    MatchEngine::new_with_map(&bundle, first, second, 0, None, true, true, Some("standard_arena")).unwrap()
}

#[test]
fn a_single_arrow_only_cancels_one_fan_arrow_in_either_seat() {
    // Real 3.8.8.6 Uryuu: attack_3 is the 3-arrow fan (30 dmg each), attack_1 is single arrow (30 dmg).
    // Test 1-to-1 clash symmetry in both seats without altering engine clash rules.
    for single in 0..2 {
        let mut e = arena("uryuu", "uryuu");
        let fan_idx = e.fighter_cfgs[1 - single].move_idx("attack_3").unwrap();
        let single_idx = e.fighter_cfgs[single].move_idx("attack_1").unwrap();
        e.fighters[0].x = 420.;
        e.fighters[1].x = 780.;
        e.enter_move(1 - single, fan_idx);
        e.fighters[1 - single].state_frame = 7; // spawns 3-arrow fan on next step
        e.enter_move(single, single_idx);
        e.fighters[single].state_frame = 5; // spawns 1 arrow on next step
        let mut saw_clash = false;
        for _ in 1..=60 {
            e.step(0, 0);
            let snapshot = e.replay_frames.last().unwrap();
            if snapshot.events.iter().filter(|ev| ev.as_str() == "proj_clash").count() == 1 {
                saw_clash = true;
                assert_eq!(e.projectiles.len(), 2);
                assert!(e.projectiles.iter().all(|p| p.owner == 1 - single));
            }
        }
        assert!(saw_clash, "expected exactly 1 projectile clash");
        assert!(e.fighters[single].hp < e.fighters[single].max_hp);
        assert_eq!(e.fighters[1 - single].hp, e.fighters[1 - single].max_hp);
    }
}

#[test]
fn a_living_super_can_clear_multiple_normals_but_does_not_clear_another_super() {
    let mut e = arena("uryuu", "uryuu");
    let m = e.fighter_cfgs[0].move_idx("ranged").unwrap();
    e.enter_move(0, m);
    e.fighters[0].state_frame = e.fighter_cfgs[0].moves[m].spec.projectiles[0].spawn_frame;
    e.spawn_move_projectiles(0);
    let proto = e.projectiles.pop().unwrap();
    // All four at the exact same location; this isolates clash priority,
    // independently of the authentic match in the preceding regression.
    for reverse in [false, true] {
        e.projectiles = [(0, true, true), (1, false, true), (1, false, false), (1,true, true)]
            .iter().enumerate().map(|(id, &(owner, is_super, piercing))| {
                let mut p = proto.clone();
                p.id = id as u32;
                p.owner = owner; p.is_super = is_super; p.piercing = piercing;
                p.x = 600.; p.y = 100.; p.vx = 0.; p.vy = 0.;
                p
            }).collect();
        if reverse { e.projectiles.reverse(); }
        e.update_projectiles_and_deflects(&mut Vec::new());
        let mut ids = e.projectiles.iter().map(|p| p.id).collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, vec![0,3], "living super priority and super↔super coexistence");
    }
}

#[test]
fn air_substitution_refills_the_arena_air_budget_and_allows_another_jump() {
    // Authentic mirrored controls on the default roster and map.
    for naruto in 0..2 {
        let mut e = if naruto == 0 { arena("naruto", "ichigo") } else { arena("ichigo", "naruto") };
        e.fighters[naruto].qi = e.rules.max_qi; // Eligibility is not the behavior under test.
        for tick in 1..=45 {
            let mut inputs = [Action::Noop; 2];
            if tick <= 34 { inputs = [Action::MoveRight; 2]; }
            if tick == 35 || tick == 36 { inputs = [Action::Jump; 2]; }
            if tick == 37 { inputs[1 - naruto] = Action::Attack; }
            if tick == 45 {
                assert!(!e.fighters[naruto].on_ground);
                assert_eq!(e.fighters[naruto].jumps_left, 0);
                assert!(e.fighters[naruto].can_escape(&e.rules));
                inputs[naruto] = Action::Escape;
            }
            e.step(inputs[0] as u8, inputs[1] as u8);
        }
        assert_eq!(e.fighters[naruto].state, FighterStateKind::Substitution);
        assert!(!e.fighters[naruto].on_ground);
        assert_eq!(e.fighters[naruto].jumps_left, FighterRuntime::FULL_JUMPS);
        for _ in 0..e.rules.substitution_special_frames {
            if e.fighters[naruto].state != FighterStateKind::Substitution { break; }
            e.step(0, 0);
        }
        assert!(!e.fighters[naruto].on_ground);
        assert!(e.action_mask_for(naruto)[Action::Jump as usize]);
        let mut a = [Action::Noop; 2]; a[naruto] = Action::Jump;
        e.step(a[0] as u8, a[1] as u8);
        assert!(e.fighters[naruto].vy > 0.);
        assert_eq!(e.fighters[naruto].jumps_left, FighterRuntime::FULL_JUMPS - 1);
    }
}

#[test]
fn air_refill_only_for_successful_substitution_that_ends_in_the_air() {
    for (name, origin_ground, destination_air, eligible, expected_jumps) in [
        ("naruto", true, true, true, FighterRuntime::FULL_JUMPS),
        ("naruto", true, false, true, 0),
        ("naruto", false, true, false, 0),
        ("ichigo", false, true, true, 0),
    ] {
        let mut e = arena(name, "uryuu");
        e.fighters[0].qi = e.rules.max_qi;
        e.fighters[0].x = 450.;
        e.fighters[0].on_ground = origin_ground;
        e.fighters[0].y = if origin_ground { 0. } else { 200. };
        e.fighters[0].jumps_left = 0;
        e.fighters[0].state = FighterStateKind::Hitstun;
        e.fighters[0].stun_remaining = 15;
        e.fighters[0].escape_cd = if eligible { 0 } else { 40 };
        e.fighters[1].x = 900.;
        e.fighters[1].y = if destination_air { 200. } else { 0. };
        e.fighters[1].on_ground = !destination_air;
        e.step(Action::Escape as u8, 0);
        assert_eq!(e.fighters[0].escapes_used, eligible as u32);
        assert_eq!(e.fighters[0].jumps_left, expected_jumps);
    }
}
