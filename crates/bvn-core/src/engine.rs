#[cfg(test)]
mod boundaries;
#[cfg(test)]
mod source_parity;
mod characters;

use crate::config::{CompiledFighter, Faction, GameDataBundle, HurtType, MapConfig, RulesConfig};
use crate::state::{
    build_observation, Action, FighterRuntime, FighterSnapshot, FighterStateKind, FrameSnapshot,
    KnockdownPhase, ProjectileRuntime, ProjectileSnapshot, NUM_ACTIONS, OBS_DIM,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn symmetric_spawn_positions(map: &MapConfig, rules: &RulesConfig, seed: u64) -> (f32, f32) {
    if seed == 0 || rules.spawn_jitter_x <= 0.0 {
        return (map.spawn_p1_x, map.spawn_p2_x);
    }
    // Deterministic symmetric jitter in [-spawn_jitter_x, +spawn_jitter_x] preserving p1_x + p2_x == width
    let u = (splitmix64(seed) >> 11) as f64 / ((1u64 << 53) as f64); // [0, 1)
    let delta = ((u * 2.0 - 1.0) as f32) * rules.spawn_jitter_x;
    let center = map.width * 0.5;
    let p1_x = (map.spawn_p1_x + delta).clamp(110.0, center - 90.0);
    let p2_x = map.width - p1_x;
    (p1_x, p2_x)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchStats {
    pub winner: i8, // -1 ongoing, 0 draw, 1 p1, 2 p2
    pub total_frames: u32,
    pub finish_reason: String,
    pub p1_hp: f32,
    pub p2_hp: f32,
    pub p1_qi: f32,
    pub p2_qi: f32,
    pub p1_damage_dealt: f32,
    pub p2_damage_dealt: f32,
    pub p1_hits_landed: u32,
    pub p2_hits_landed: u32,
    pub p1_max_combo: u32,
    pub p2_max_combo: u32,
    pub p1_blocks: u32,
    pub p2_blocks: u32,
    pub p1_ghost_steps: u32,
    pub p2_ghost_steps: u32,
    pub p1_escapes: u32,
    pub p2_escapes: u32,
    pub p1_counters: u32,
    pub p2_counters: u32,
    pub p1_guard_breaks: u32,
    pub p2_guard_breaks: u32,
}

#[derive(Debug, Clone)]
pub struct StepResult {
    pub obs_p1: [f32; OBS_DIM],
    pub obs_p2: [f32; OBS_DIM],
    pub done: bool,
    pub winner: i8,
    pub damage_dealt_p1: f32,
    pub damage_dealt_p2: f32,
    pub frame: u32,
}

#[derive(Debug, Clone)]
struct PendingHit {
    target_idx: usize,
    attacker_idx: usize,
    source_move: usize,
    source_cast: u64,
    source_x: f32,
    source_vx: f32,
    is_projectile: bool,
    projectile_id: Option<u32>,
    damage: f32,
    hitstun: u32,
    blockstun: u32,
    guard_damage: f32,
    knockback_x: f32,
    knockback_y: f32,
    breaks_guard: bool,
    strong_guard_break: bool,
    anti_guard: bool,
    is_throw: bool,
    hurt_type: HurtType,
    direct_down_frames: u32,
    is_intermediate_multihit: bool,
    hit_pull_x: f32,
    hitbox_center_x: f32,
    hit_gap_override: Option<u32>,
    no_escape: bool,
    is_bisha_or_super: bool,
    attacker_facing: f32,
}

#[derive(Debug, Clone)]
pub struct MatchEngine {
    pub rules: RulesConfig,
    pub map: MapConfig,
    pub fighter_cfgs: [CompiledFighter; 2],
    pub fighters: [FighterRuntime; 2],
    character: [characters::CharacterState; 2],
    pub projectiles: Vec<ProjectileRuntime>,
    pub next_proj_id: u32,
    air_back_cross: bool,
    pub frame: u32,
    pub done: bool,
    pub winner: i8,
    pub finish_reason: String,
    pub seed: u64,
    pub mirror_p2: bool,
    pub record_replay: bool,
    delay_buffer: VecDeque<FrameSnapshot>,
    pub replay_frames: Vec<FrameSnapshot>,
    pub replay_actions: Vec<[u8; 2]>,
}

impl MatchEngine {
    pub fn new(
        bundle: &GameDataBundle,
        p1_id: &str,
        p2_id: &str,
        seed: u64,
        obs_delay_override: Option<usize>,
        mirror_p2: bool,
        record_replay: bool,
    ) -> Result<Self, String> {
        Self::new_with_map(
            bundle,
            p1_id,
            p2_id,
            seed,
            obs_delay_override,
            mirror_p2,
            record_replay,
            None,
        )
    }

    pub fn new_with_map(
        bundle: &GameDataBundle,
        p1_id: &str,
        p2_id: &str,
        seed: u64,
        obs_delay_override: Option<usize>,
        mirror_p2: bool,
        record_replay: bool,
        map_id: Option<&str>,
    ) -> Result<Self, String> {
        let p1_cfg = bundle
            .fighters
            .get(p1_id)
            .ok_or_else(|| format!("Unknown fighter id: {}", p1_id))?
            .clone();
        let p2_cfg = bundle
            .fighters
            .get(p2_id)
            .ok_or_else(|| format!("Unknown fighter id: {}", p2_id))?
            .clone();

        let mut rules = bundle.rules.clone();
        if let Some(d) = obs_delay_override {
            rules.obs_delay_frames = d;
        }
        let map = bundle.resolve_map(map_id)?.clone();
        let (spawn_p1, spawn_p2) = symmetric_spawn_positions(&map, &rules, seed);
        let f1 = FighterRuntime::new(&p1_cfg, &rules, spawn_p1, 1.0);
        let f2 = FighterRuntime::new(&p2_cfg, &rules, spawn_p2, -1.0);

        let mut engine = Self {
            rules,
            map,
            fighter_cfgs: [p1_cfg, p2_cfg],
            fighters: [f1, f2],
            character: Default::default(),
            projectiles: Vec::with_capacity(16),
            next_proj_id: 1,
            air_back_cross: false,
            frame: 0,
            done: false,
            winner: -1,
            finish_reason: String::new(),
            seed,
            mirror_p2,
            record_replay,
            delay_buffer: VecDeque::with_capacity(32),
            replay_frames: Vec::new(),
            replay_actions: Vec::new(),
        };
        engine.init_buffers();
        Ok(engine)
    }

    fn init_buffers(&mut self) {
        self.delay_buffer.clear();
        self.replay_frames.clear();
        self.replay_actions.clear();
        let snap = self.capture_snapshot(Vec::new());
        let cap = self.rules.obs_delay_frames + 1;
        for _ in 0..cap {
            self.delay_buffer.push_back(snap.clone());
        }
        if self.record_replay {
            self.replay_frames.push(snap);
        }
    }

    pub fn reset(&mut self, seed: u64) -> ([f32; OBS_DIM], [f32; OBS_DIM]) {
        self.reset_with_qi(seed, None, None)
    }

    pub fn reset_with_qi(
        &mut self,
        seed: u64,
        qi_p1: Option<f32>,
        qi_p2: Option<f32>,
    ) -> ([f32; OBS_DIM], [f32; OBS_DIM]) {
        self.seed = seed;
        let (spawn_p1, spawn_p2) = symmetric_spawn_positions(&self.map, &self.rules, seed);
        self.fighters[0] =
            FighterRuntime::new(&self.fighter_cfgs[0], &self.rules, spawn_p1, 1.0);
        self.fighters[1] =
            FighterRuntime::new(&self.fighter_cfgs[1], &self.rules, spawn_p2, -1.0);
        if let Some(q) = qi_p1 {
            if q.is_finite() {
                self.fighters[0].qi = q.clamp(0.0, self.rules.max_qi);
            }
        }
        if let Some(q) = qi_p2 {
            if q.is_finite() {
                self.fighters[1].qi = q.clamp(0.0, self.rules.max_qi);
            }
        }
        self.projectiles.clear();
        self.next_proj_id = 1;
        self.air_back_cross = false;
        self.character = Default::default();
        self.frame = 0;
        self.done = false;
        self.winner = -1;
        self.finish_reason.clear();
        self.init_buffers();
        self.current_observations()
    }

    pub fn current_observations(&self) -> ([f32; OBS_DIM], [f32; OBS_DIM]) {
        let current = self.delay_buffer.back().unwrap();
        let delayed = self.delay_buffer.front().unwrap();
        let obs_p1 = build_observation(current, delayed, 0, self.mirror_p2, &self.rules, &self.map);
        let obs_p2 = build_observation(current, delayed, 1, self.mirror_p2, &self.rules, &self.map);
        (obs_p1, obs_p2)
    }

    /// Zero-leak legal action mask computed strictly from the player's own 0-frame state.
    pub fn action_mask_for(&self, i: usize) -> [bool; NUM_ACTIONS] {
        let mut mask = [false; NUM_ACTIONS];
        mask[Action::Noop as usize] = true;
        let f = &self.fighters[i];
        let next_sf = f.state_frame + 1;

        if f.guard_release_left > 0 {
            return mask;
        }
        match f.state {
            FighterStateKind::Guard if self.rules.guard_release_frames > 0 => {
                mask[Action::Guard as usize] = true;
                mask[Action::Dash as usize] = f.ghost_dash_window > 1 && !f.stamina_overload;
            }
            FighterStateKind::Hitstun => {
                if f.can_escape(&self.rules) {
                    mask[Action::Escape as usize] = true;
                }
            }
            FighterStateKind::Blockstun => {
                // Buffer a defense/dash for release (including an opponent ghost cancel).
                // Never ask whether that opponent actually chose GhostStep this frame.
                mask[Action::Guard as usize] = f.on_ground;
                mask[Action::Dash as usize] = !f.stamina_overload;
            }
            FighterStateKind::GuardBreak
            | FighterStateKind::Wakeup
            | FighterStateKind::ReiatsuBurst => {}
            FighterStateKind::Knockdown => {
                if self.can_fast_wakeup(f, next_sf, f.fast_wakeup_window.saturating_sub(1)) {
                    mask[Action::Dash as usize] = true;
                }
            }
            FighterStateKind::Substitution => {
                mask[Action::MoveLeft as usize] = true;
                mask[Action::MoveRight as usize] = true;
                if next_sf >= self.rules.substitution_dash_cancel_start
                    && !f.stamina_overload
                {
                    mask[Action::Dash as usize] = true;
                }
                if next_sf >= self.rules.substitution_special_frames && f.on_ground {
                    mask[Action::Guard as usize] = true;
                }
            }
            FighterStateKind::Dash => {
                if next_sf >= 4 {
                    for a_idx in (7..=16).chain([Action::ThrowSkill as usize]) {
                        let act = Action::from_u8(a_idx as u8);
                        if let Some(name) = self.action_to_move_name(act, f.on_ground, None) {
                            if let Some(m_idx) = self.fighter_cfgs[i].move_idx(name) {
                                if self.can_pay_move_cost(i, m_idx) {
                                    mask[a_idx] = true;
                                }
                            }
                        }
                    }
                }
            }
            FighterStateKind::Attack => {
                if let Some(m_idx) = f.current_move_idx {
                    let [cancel_s, cancel_e] = self.fighter_cfgs[i].moves[m_idx].spec.cancel_window;
                    if cancel_e > 0
                        && next_sf >= cancel_s
                        && next_sf <= cancel_e
                        && (f.move_has_hit || f.move_was_blocked)
                    {
                        for a_idx in (7..=16).chain([Action::ThrowSkill as usize]) {
                            let act = Action::from_u8(a_idx as u8);
                            if let Some(target_idx) = self.resolve_cancel_target(i, m_idx, act) {
                                if self.can_pay_move_cost(i, target_idx) {
                                    mask[a_idx] = true;
                                }
                            }
                        }
                    }
                }
            }
            FighterStateKind::GhostStep => {
                if (f.ghost_lunge_dir == 0.0 && next_sf >= 2)
                    || next_sf > self.rules.ghost_step_invuln_frames {
                    self.fill_neutral_mask(i, &mut mask);
                }
            }
            FighterStateKind::Idle
            | FighterStateKind::Walk
            | FighterStateKind::Jump
            | FighterStateKind::Guard => {
                self.fill_neutral_mask(i, &mut mask);
            }
        }

        self.character_input_mask(i, &mut mask);
        let directional = f.can_ghost_step(&self.rules, &self.fighter_cfgs[i]);
        mask[Action::GhostRise as usize] = directional;
        mask[Action::GhostDown as usize] = directional;
        if self.mirror_p2 && i == 1 {
            mask.swap(Action::MoveLeft as usize, Action::MoveRight as usize);
        }
        mask
    }

    fn fill_neutral_mask(&self, i: usize, mask: &mut [bool; NUM_ACTIONS]) {
        let f = &self.fighters[i];
        mask[Action::MoveLeft as usize] = true;
        mask[Action::MoveRight as usize] = true;
        if f.jumps_left > 0 {
            mask[Action::Jump as usize] = true;
        }
        if f.on_ground && f.y > self.map.floor_y + 1.0 {
            mask[Action::JumpDown as usize] = true;
        }
        if f.on_ground {
            mask[Action::Guard as usize] = true;
        }
        if !f.stamina_overload {
            mask[Action::Dash as usize] = true;
        }
        for a_idx in (7..=16).chain([Action::ThrowSkill as usize]) {
            let act = Action::from_u8(a_idx as u8);
            if let Some(name) = self.action_to_move_name(act, f.on_ground, None) {
                if let Some(m_idx) = self.fighter_cfgs[i].move_idx(name) {
                    if self.can_pay_move_cost(i, m_idx) {
                        mask[a_idx] = true;
                    }
                }
            }
        }
    }

    pub fn current_action_masks(&self) -> ([bool; NUM_ACTIONS], [bool; NUM_ACTIONS]) {
        (self.action_mask_for(0), self.action_mask_for(1))
    }

    fn capture_snapshot(&self, events: Vec<String>) -> FrameSnapshot {
        let f0 = FighterSnapshot::from_runtime(&self.fighters[0], &self.fighter_cfgs[0], &self.rules);
        let f1 = FighterSnapshot::from_runtime(&self.fighters[1], &self.fighter_cfgs[1], &self.rules);
        let projs = self
            .projectiles
            .iter()
            .filter(|p| p.alive)
            .map(|p| ProjectileSnapshot {
                id: p.id,
                owner: p.owner,
                x: p.x,
                y: p.y,
                vx: p.vx,
                vy: p.vy,
                w: p.w,
                h: p.h,
                is_super: p.is_super,
                color: p.color.clone(),
            })
            .collect();
        FrameSnapshot {
            frame: self.frame,
            fighters: [f0, f1],
            projectiles: projs,
            events,
        }
    }

    pub fn step(&mut self, raw_act_p1: u8, raw_act_p2: u8) -> StepResult {
        if self.done {
            let (o1, o2) = self.current_observations();
            return StepResult {
                obs_p1: o1,
                obs_p2: o2,
                done: true,
                winner: self.winner,
                damage_dealt_p1: 0.0,
                damage_dealt_p2: 0.0,
                frame: self.frame,
            };
        }

        let act1 = Action::from_u8(raw_act_p1);
        let act2_raw = Action::from_u8(raw_act_p2);
        let act2 = if self.mirror_p2 {
            act2_raw.mirror_horizontal()
        } else {
            act2_raw
        };
        let actions = [act1, act2];
        let prev = [Action::from_u8(self.fighters[0].last_action), Action::from_u8(self.fighters[1].last_action)];

        if self.record_replay {
            self.replay_actions.push([raw_act_p1, raw_act_p2]);
        }

        self.frame += 1;
        let hp_before = [self.fighters[0].hp, self.fighters[1].hp];
        let mut events: Vec<String> = Vec::new();

        let escaping = [0, 1].map(|i| actions[i] == Action::Escape
            && self.fighters[i].can_escape(&self.rules));
        // 1. Tick per-frame cooldowns & invuln
        for i in 0..2 {
            self.fighters[i].last_action = actions[i] as u8;
            self.fighters[i].ghost_dash_window = self.fighters[i].ghost_dash_window.saturating_sub(1);
            self.fighters[i].be_hit_gap = self.fighters[i].be_hit_gap.saturating_sub(1);
            self.fighters[i].super_armor_timer = self.fighters[i].super_armor_timer.saturating_sub(1);
            self.fighters[i].hurt_fly_min_frames = self.fighters[i].hurt_fly_min_frames.saturating_sub(1);
            self.fighters[i].fast_wakeup_window = self.fighters[i].fast_wakeup_window.saturating_sub(1);
            if self.fighters[i].escape_cd > 0 {
                self.fighters[i].escape_cd -= 1;
            }
            if self.fighters[i].invuln_frames > 0 {
                self.fighters[i].invuln_frames -= 1;
            }
            if self.fighters[i].drop_through_timer > 0 {
                self.fighters[i].drop_through_timer -= 1;
            }
        }

        // 2. Special Escape (Reiatsu Burst / Substitution Jutsu)
        let origins = self.fighters.each_ref().map(|f| (f.x, f.y, f.facing));
        let mut burst_triggers: [bool; 2] = [false, false];
        for i in 0..2 {
            if escaping[i] {
                self.trigger_escape(i, origins[1 - i], &mut burst_triggers, &mut events);
            }
        }

        // Apply Reiatsu Burst shockwaves (simultaneously if both triggered)
        for i in 0..2 {
            if burst_triggers[i] {
                let opp = 1 - i;
                let dx = self.fighters[opp].x - self.fighters[i].x;
                let dy = self.fighters[opp].y - self.fighters[i].y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= self.rules.reiatsu_burst_radius && self.fighters[opp].can_receive_hit() {
                    self.clear_chain(opp);
                    let dir = if dx.abs() < 1e-4 {
                        self.fighters[i].facing
                    } else if dx > 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let dmg = self.rules.reiatsu_burst_damage.min(self.fighters[opp].hp);
                    self.fighters[opp].hp = (self.fighters[opp].hp - dmg).max(0.0);
                    self.fighters[i].total_damage_dealt += dmg;
                    self.fighters[opp].vx = dir * 13.5;
                    self.fighters[opp].vy = 9.0;
                    self.fighters[opp].on_ground = false;
                    self.fighters[opp].state = FighterStateKind::Knockdown;
                    self.fighters[opp].knockdown_phase = KnockdownPhase::AirFly;
                    self.fighters[opp].hurt_fly_min_frames = self.rules.hurt_fly_min_frames;
                    self.fighters[opp].hurt_y_max = self.fighters[opp].y;
                    self.fighters[opp].is_heavy_down = false;
                    self.fighters[opp].state_frame = 0;
                    self.fighters[opp].stun_remaining = 0;
                    self.fighters[opp].be_hit_gap = self.rules.hurt_gap_frames;
                    self.fighters[opp].current_move_idx = None;
                    self.fighters[opp].hit_no_escape = true;
                    events.push(format!("p{}_reiatsu_burst_hit", i + 1));
                }
            }
        }

        // 3. Atomic directional movement: 17 rises, 19 lunges or dives according
        // to the actual grounded state. Neither a prior action nor a hit is required.
        // Snapshot both eligibility decisions before either can release opposing blockstun.
        let directional = [0, 1].map(|i| matches!(actions[i], Action::GhostRise | Action::GhostDown)
            && self.fighters[i].can_ghost_step(&self.rules, &self.fighter_cfgs[i]));
        let origin = [self.fighters[0].x, self.fighters[1].x];
        let mut fallback_facing = [self.fighters[0].facing, self.fighters[1].facing];
        for i in 0..2 {
            if directional[i] {
                fallback_facing[i] = self.trigger_ghost_step(i, actions[i], origin[1-i], &mut events);
            }
        }
        // Movement commits for both seats before either looks up the other's
        // destination to turn. In particular, a simultaneous lunge may cross
        // a rising opponent. Seat 0 must not look at an obsolete position.
        let end = [self.fighters[0].x, self.fighters[1].x];
        for i in 0..2 {
            if directional[i] {
                let dx = end[1-i] - end[i];
                self.fighters[i].facing = if dx.abs() < 1e-4 { fallback_facing[i] } else { dx.signum() };
            }
        }

        // 4. Advance ongoing non-actionable states & handle input dispatch
        for i in 0..2 {
            self.update_fighter_state_and_input(i, actions[i], prev[i], &mut events);
        }

        // 5. Spawn projectiles from active moves
        for i in 0..2 {
            self.spawn_move_projectiles(i);
        }

        // 6. Physics integration (gravity, platform landing, walls, HurtFly bounce/slam)
        let before_physics = [self.fighters[0].x, self.fighters[1].x];
        for i in 0..2 {
            self.integrate_physics(i, &mut events);
            // Competition rule: substituting into the air restores the air-action
            // budget. Check after platform/floor contact at the destination, not
            // the old location (or merely the opponent's pre-teleport height).
            let f = &mut self.fighters[i];
            if !f.on_ground && f.state == FighterStateKind::Substitution && f.state_frame == 1 {
                f.jumps_left = FighterRuntime::FULL_JUMPS;
            }
        }

        // 7. Grounded body pushbox separation (allows airborne cross-up!)
        self.resolve_body_push(before_physics);
        for i in 0..2 {
            let dx = self.fighters[1-i].x - self.fighters[i].x;
            if self.fighters[i].state == FighterStateKind::GhostStep
                && self.fighters[i].ghost_lunge_dir != 0.0 && dx.abs() > 1e-4 {
                self.fighters[i].facing = dx.signum();
            }
        }

        // 8. Projectile movement, clashes & sword deflection
        self.update_projectiles_and_deflects(&mut events);

        // 9. Simultaneous Hit Detection (Melee + Projectiles)
        let pending_hits = self.collect_hits();
        self.apply_hits(pending_hits, &mut events);
        if !self.rules.training_mode {
            let min_hits = self.rules.dropped_combo_min_hits.max(1);
            for i in 0..2 {
                let f = &self.fighters[i];
                if f.state == FighterStateKind::Hitstun
                    && f.combo_hits_taken >= min_hits
                    && f.stun_remaining == 0
                {
                    self.protected_knockdown(i);
                    events.push(format!("p{}_dropped_combo_knockdown", i + 1));
                }
            }
        }

        // 10. Stamina regeneration & overload recovery
        for i in 0..2 {
            if self.rules.auto_direct && self.fighters[i].state == FighterStateKind::Idle {
                let dx = self.fighters[1 - i].x - self.fighters[i].x;
                if dx.abs() > f32::EPSILON { self.fighters[i].facing = dx.signum(); }
            }
            self.update_stamina_regen(i);
        }

        // 11. Check KO / Timeout
        let p1_dead = self.fighters[0].hp <= 0.0;
        let p2_dead = self.fighters[1].hp <= 0.0;
        if p1_dead && p2_dead {
            self.done = true;
            self.winner = 0;
            self.finish_reason = "double_ko".to_string();
        } else if p2_dead {
            self.done = true;
            self.winner = 1;
            self.finish_reason = "ko".to_string();
        } else if p1_dead {
            self.done = true;
            self.winner = 2;
            self.finish_reason = "ko".to_string();
        } else if self.rules.round_time_frames > 0 && self.frame >= self.rules.round_time_frames {
            self.done = true;
            let r1 = self.fighters[0].hp / self.fighters[0].max_hp;
            let r2 = self.fighters[1].hp / self.fighters[1].max_hp;
            if (r1 - r2).abs() < 1e-6 {
                self.winner = 0;
            } else if r1 > r2 {
                self.winner = 1;
            } else {
                self.winner = 2;
            }
            self.finish_reason = "timeout".to_string();
        }

        // 12. Push snapshot to 0.25s delay ring buffer & optional replay log
        let snap = self.capture_snapshot(events);
        self.delay_buffer.push_back(snap.clone());
        while self.delay_buffer.len() > self.rules.obs_delay_frames + 1 {
            self.delay_buffer.pop_front();
        }
        if self.record_replay {
            self.replay_frames.push(snap);
        }

        let (obs_p1, obs_p2) = self.current_observations();
        let dmg_p1 = (hp_before[1] - self.fighters[1].hp).max(0.0);
        let dmg_p2 = (hp_before[0] - self.fighters[0].hp).max(0.0);

        StepResult {
            obs_p1,
            obs_p2,
            done: self.done,
            winner: self.winner,
            damage_dealt_p1: dmg_p1,
            damage_dealt_p2: dmg_p2,
            frame: self.frame,
        }
    }

    fn spend_stamina(&mut self, idx: usize, cost: f32) {
        let f = &mut self.fighters[idx];
        if cost <= 0.0 { return; }
        let overloaded_now = cost > f.stamina;
        f.stamina_overload |= overloaded_now;
        f.stamina = (f.stamina - cost).max(0.0);
        let normal_delay = self.rules.fps * 4 / 5;
        f.stamina_delay = if overloaded_now {
            self.rules.stamina_overload_delay_frames.max(normal_delay)
        } else {
            normal_delay
        };
    }

    fn trigger_escape(&mut self, i: usize, opponent: (f32, f32, f32), burst_triggers: &mut [bool; 2], events: &mut Vec<String>) {
        let opp = 1 - i;
        let faction = self.fighter_cfgs[i].config.faction;
        self.fighters[i].qi -= self.rules.escape_qi_cost;
        if faction == Faction::Bleach {
            self.spend_stamina(i, self.rules.escape_stamina_cost);
        } else {
            let f = &mut self.fighters[i];
            f.hp = (f.hp + f.last_hit_damage).min(f.max_hp);
        }
        self.fighters[i].escape_cd = self.rules.escape_cooldown_frames;
        self.fighters[i].escapes_used += 1;
        self.clear_chain(i);
        self.fighters[i].combo_hits_taken = 0;
        self.fighters[i].combo_stun_meter = 0.0;
        self.fighters[i].stun_remaining = 0;
        self.fighters[i].current_move_idx = None;
        self.fighters[i].hit_no_escape = false;
        self.fighters[opp].current_combo_dealt = 0;

        match faction {
            Faction::Bleach => {
                self.fighters[i].state = FighterStateKind::ReiatsuBurst;
                self.fighters[i].state_frame = 0;
                self.fighters[i].invuln_frames = self.rules.reiatsu_burst_invuln_frames;
                self.fighters[i].super_armor_timer = self.rules.reiatsu_burst_invuln_frames + 12;
                self.fighters[i].vx = 0.0;
                self.fighters[i].vy = 0.0;
                burst_triggers[i] = true;
                events.push(format!("p{}_reiatsu_burst", i + 1));
            }
            Faction::Naruto => {
                // Approximate separation on Arena maps without the native camera bounds.
                let (opp_x, opp_y, _) = opponent;
                let dir = (self.fighters[i].x - opp_x).signum();
                let desired_x = self.fighters[i].x + dir * self.rules.substitution_behind_dist;
                let margin = self.fighter_cfgs[i].config.body_width * 0.5 + 8.0;
                let clamped_x = desired_x.clamp(margin, self.map.width - margin);
                self.fighters[i].x = clamped_x;
                self.fighters[i].y = opp_y;
                self.fighters[i].vx = 0.0;
                self.fighters[i].vy = 0.0;
                self.fighters[i].facing = if opp_x >= clamped_x { 1.0 } else { -1.0 };
                self.fighters[i].state = FighterStateKind::Substitution;
                self.fighters[i].state_frame = 0;
                self.fighters[i].invuln_frames = self.rules.substitution_invuln_frames;
                // Substitution restores stamina and the last hit only.
                self.fighters[i].stamina =
                    (self.fighters[i].stamina + self.rules.substitution_stamina_refund)
                        .min(self.rules.max_stamina);
                if self.fighters[i].stamina >= self.rules.stamina_overload_threshold {
                    self.fighters[i].stamina_overload = false;
                }
                events.push(format!("p{}_substitution", i + 1));
            }
        }
    }

    /// End one incoming combo; damage scaling, escape locks and skill identity never leak
    /// across knockdown recovery, faction escape, a reset, or an independent exchange.
    fn clear_chain(&mut self, def: usize) {
        let f = &mut self.fighters[def];
        f.combo_hits_taken = 0;
        f.combo_stun_meter = 0.0;
        f.combo_damage_taken = 0.0;
        f.ghost_chain_count = 0;
        f.skill_casts_taken.clear();
        f.combo_escape_locked = false;
        f.hit_no_escape = false;
        f.knockdown_protected = false;
        f.knockdown_phase = KnockdownPhase::None;
        f.hurt_fly_min_frames = 0;
        f.hurt_y_max = 0.0;
        f.is_heavy_down = false;
        f.lie_frames_remaining = 0;
        f.fast_wakeup_window = 0;
        self.fighters[1 - def].current_combo_dealt = 0;
    }

    fn can_fast_wakeup(&self, f: &FighterRuntime, sf: u32, window: u32) -> bool {
        if f.knockdown_protected
            || f.is_heavy_down
            || f.combo_damage_taken > self.rules.fast_wakeup_max_combo_damage
            || f.stamina < self.rules.fast_wakeup_stamina_cost
        {
            return false;
        }
        match f.knockdown_phase {
            KnockdownPhase::Bounce => window > 0,
            KnockdownPhase::Lie => f.on_ground && (window > 0 || sf >= 10),
            KnockdownPhase::None => f.on_ground && sf >= 10,
            KnockdownPhase::AirFly => false,
        }
    }

    fn protected_knockdown(&mut self, def: usize) {
        let f = &mut self.fighters[def];
        f.state = FighterStateKind::Knockdown;
        f.state_frame = 0;
        f.current_move_idx = None;
        f.stun_remaining = 0;
        f.knockdown_protected = true;
        f.hit_no_escape = true;
        f.ghost_landing_lag = false;
        f.fast_wakeup_window = 0;
        f.is_heavy_down = false;
        f.hurt_fly_min_frames = 0;
        if f.on_ground {
            f.knockdown_phase = KnockdownPhase::Lie;
            f.lie_frames_remaining = self.rules.knockdown_frames;
        } else {
            f.knockdown_phase = KnockdownPhase::AirFly;
            f.hurt_y_max = f.y;
            f.lie_frames_remaining = 0;
        }
    }

    fn trigger_ghost_step(&mut self, i: usize, direction: Action, opp_x: f32, events: &mut Vec<String>) -> f32 {
        let opp = 1 - i;
        let self_x = self.fighters[i].x;
        // Competitive BVN corner rule: if pinned near a corner, ghost-step away from corner!
        let dir = if self_x <= 95.0 {
            1.0
        } else if self_x >= self.map.width - 95.0 {
            -1.0
        } else if (opp_x - self_x).abs() < 1e-4 {
            self.fighters[i].facing
        } else if opp_x > self_x {
            1.0
        } else {
            -1.0
        };

        self.spend_stamina(i, self.rules.ghost_step_stamina_cost);
        self.fighters[i].qi = (self.fighters[i].qi - self.rules.ghost_step_qi_cost).max(0.0);
        debug_assert!(matches!(direction, Action::GhostRise | Action::GhostDown));
        let rising = direction == Action::GhostRise;
        let falling = direction == Action::GhostDown && !self.fighters[i].on_ground;
        let dir = if direction == Action::GhostDown && !falling
            && self_x > 95.0 && self_x < self.map.width - 95.0 {
            self.fighters[i].facing
        } else { dir };
        // Ground lunge starts stationary, then travels 4 units per 60 Hz callback.
        self.fighters[i].ghost_lunge_dir = if rising || falling { 0.0 } else { dir };
        self.fighters[i].vx = 0.0;
        self.fighters[i].rise_age = (rising && self.fighters[i].on_ground
            && self.fighter_cfgs[i].config.id == "ichigo").then_some(0);
        self.fighters[i].ghost_diving = falling && self.fighter_cfgs[i].config.id == "ichigo";
        if rising {
            self.fighters[i].on_ground = false;
            self.fighters[i].vy = self.fighter_cfgs[i].config.jump_velocity;
            self.fighters[i].ghost_landing_lag = true;
            events.push(format!("p{}_ghost_rise", i + 1));
        } else if falling {
            self.fighters[i].vy = if self.fighters[i].ghost_diving {
                -7.5 // std_dive: 15 source velocity units per two samples
            } else { self.rules.max_fall_speed };
            self.fighters[i].ghost_landing_lag = true;
            events.push(format!("p{}_ghost_dive", i + 1));
        } else {
            events.push(format!("p{}_ghost_ground_lunge", i + 1));
        }
        // Cancel rewards belong to an active, connected cast; a free move from
        // neutral must not consume a stale hit/guard flag from a finished attack.
        let cancelling = self.fighters[i].state == FighterStateKind::Attack;
        let opp_in_combo = self.fighters[opp].state == FighterStateKind::Hitstun
            || (self.fighters[opp].state == FighterStateKind::Knockdown
                && self.fighters[opp].knockdown_phase == KnockdownPhase::AirFly
                && !self.fighters[opp].knockdown_protected);
        if cancelling && self.fighters[i].move_has_hit
            && opp_in_combo
            && self.fighters[opp].combo_hits_taken > 0 {
            self.fighters[opp].ghost_chain_count += 1;
        }
        if cancelling && self.fighters[i].move_was_blocked && self.fighters[opp].state == FighterStateKind::Blockstun
            && self.fighters[opp].blocked_by_cast == Some(self.fighters[i].cast_id) {
            // Release before simultaneous action dispatch: a buffered defensive dash keeps its i-frames.
            let f = &mut self.fighters[opp];
            f.state = if !f.on_ground { FighterStateKind::Jump } else if f.last_action == Action::Guard as u8 { FighterStateKind::Guard } else { FighterStateKind::Idle };
            f.state_frame = self.rules.guard_startup_frames;
            f.stun_remaining = 0;
            f.blocked_by_cast = None;
            f.guard_release_left = 0;
            f.ghost_dash_window = 2; // current input and the first input after release
            events.push(format!("p{}_ghost_guard_release", opp + 1));
        }
        self.fighters[i].state = FighterStateKind::GhostStep;
        self.fighters[i].state_frame = 0;
        self.fighters[i].current_move_idx = None;
        self.fighters[i].move_has_hit = false;
        self.fighters[i].move_was_blocked = false;
        self.fighters[i].invuln_frames = self.rules.ghost_step_invuln_frames;
        self.fighters[i].ghost_steps_used += 1;
        events.push(format!("p{}_ghost_step", i + 1));
        dir // if both finish at the same x, keep a stable, mirrored direction
    }

    fn update_fighter_state_and_input(&mut self, i: usize, act: Action, prev: Action, events: &mut Vec<String>) {
        let state = self.fighters[i].state;
        self.fighters[i].state_frame += 1;
        if self.fighters[i].guard_release_left > 0 {
            self.fighters[i].guard_release_left -= 1;
            return;
        }

        match state {
            FighterStateKind::Hitstun | FighterStateKind::Blockstun | FighterStateKind::GuardBreak => {
                if self.fighters[i].stun_remaining > 0 {
                    self.fighters[i].stun_remaining -= 1;
                }
                if self.fighters[i].stun_remaining == 0 {
                    if state == FighterStateKind::Hitstun
                        && self.fighters[i].combo_hits_taken >= self.rules.dropped_combo_min_hits.max(1)
                        && !self.rules.training_mode
                    {
                        // A real hit on this last frame still continues the combo. Resolve a
                        // dropped chain after collision resolution, not before the hitboxes.
                        return;
                    }
                    if state == FighterStateKind::Hitstun { self.clear_chain(i); }
                    self.fighters[i].state = if self.fighters[i].on_ground {
                        FighterStateKind::Idle
                    } else {
                        FighterStateKind::Jump
                    };
                    self.fighters[i].state_frame = 0;
                    if state == FighterStateKind::Blockstun {
                        self.fighters[i].blocked_by_cast = None;
                        if act == Action::Guard && self.fighters[i].on_ground {
                            self.fighters[i].state = FighterStateKind::Guard;
                            self.fighters[i].state_frame = self.rules.guard_startup_frames;
                        } else if act == Action::Dash && !self.fighters[i].stamina_overload {
                            self.start_dash(i, self.fighters[i].facing);
                        }
                    }
                }
                return;
            }
            FighterStateKind::Knockdown => {
                // Fast wake-up with Dash (快起) during 3.7 bounce window or eligible ground lie
                if self.can_fast_wakeup(&self.fighters[i], self.fighters[i].state_frame, self.fighters[i].fast_wakeup_window)
                    && act == Action::Dash
                {
                    self.spend_stamina(i, self.rules.fast_wakeup_stamina_cost);
                    self.fighters[i].state = FighterStateKind::Wakeup;
                    self.fighters[i].state_frame = 0;
                    self.fighters[i].invuln_frames = self.rules.wakeup_invuln_frames;
                    self.fighters[i].vx *= 0.4;
                    self.fighters[i].vy = 0.0;
                    self.clear_chain(i);
                    events.push(format!("p{}_fast_wakeup", i + 1));
                    return;
                }
                let should_wakeup = match self.fighters[i].knockdown_phase {
                    KnockdownPhase::Lie => {
                        if self.fighters[i].on_ground {
                            if self.fighters[i].lie_frames_remaining > 0 {
                                self.fighters[i].lie_frames_remaining -= 1;
                            }
                            self.fighters[i].lie_frames_remaining == 0
                        } else {
                            false
                        }
                    }
                    KnockdownPhase::None => {
                        self.fighters[i].on_ground
                            && self.fighters[i].state_frame >= self.rules.knockdown_frames
                    }
                    KnockdownPhase::AirFly | KnockdownPhase::Bounce => false,
                };
                if should_wakeup {
                    self.fighters[i].state = FighterStateKind::Wakeup;
                    self.fighters[i].state_frame = 0;
                    self.fighters[i].invuln_frames = self.rules.wakeup_invuln_frames;
                    self.clear_chain(i);
                }
                return;
            }
            FighterStateKind::Wakeup => {
                if self.fighters[i].state_frame >= 8 {
                    self.fighters[i].state = FighterStateKind::Idle;
                    self.fighters[i].state_frame = 0;
                }
                return;
            }
            FighterStateKind::ReiatsuBurst => {
                if self.fighters[i].state_frame >= 12 {
                    self.fighters[i].state = if self.fighters[i].on_ground {
                        FighterStateKind::Idle
                    } else {
                        FighterStateKind::Jump
                    };
                    self.fighters[i].state_frame = 0;
                }
                return;
            }
            FighterStateKind::Substitution => {
                // Frames 1..8 invuln with free left/right drift; frames 7..10 dash-cancelable
                let walk = self.fighter_cfgs[i].config.walk_speed;
                if act == Action::MoveLeft {
                    self.fighters[i].vx = -walk;
                    self.fighters[i].facing = -1.0;
                } else if act == Action::MoveRight {
                    self.fighters[i].vx = walk;
                    self.fighters[i].facing = 1.0;
                } else {
                    self.fighters[i].vx *= 0.7;
                }
                if self.fighters[i].state_frame >= self.rules.substitution_dash_cancel_start
                    && act == Action::Dash
                    && !self.fighters[i].stamina_overload
                {
                    self.start_dash(i, self.fighters[i].facing);
                    return;
                }
                if self.fighters[i].state_frame >= self.rules.substitution_special_frames {
                    self.fighters[i].state = if act == Action::Guard && self.fighters[i].on_ground {
                        FighterStateKind::Guard
                    } else if self.fighters[i].on_ground {
                        FighterStateKind::Idle
                    } else {
                        FighterStateKind::Jump
                    };
                    self.fighters[i].state_frame = 0;
                }
                return;
            }
            FighterStateKind::GhostStep => {
                let dir = self.fighters[i].ghost_lunge_dir;
                if dir != 0.0 {
                    let sf = self.fighters[i].state_frame;
                    let duration = self.rules.ghost_step_invuln_frames.max(2);
                    self.fighters[i].vx = if (2..=duration).contains(&sf) {
                        dir * self.rules.ghost_step_distance / (duration - 1) as f32
                    } else { 0.0 };
                    if sf <= duration { return; }
                    self.fighters[i].ghost_lunge_dir = 0.0;
                }
                // Vertical moves have separate landing recovery.
                if self.fighters[i].state_frame >= 2 && self.try_start_action_from_neutral(i, act) {
                    return;
                }
                if self.fighters[i].state_frame >= 5 {
                    self.fighters[i].state = if self.fighters[i].on_ground {
                        FighterStateKind::Idle
                    } else {
                        FighterStateKind::Jump
                    };
                    self.fighters[i].state_frame = 0;
                }
                return;
            }
            FighterStateKind::Dash => {
                let measured = self.fighters[i].on_ground && self.fighter_cfgs[i].config.id == "ichigo";
                let dash_frames = if measured { 29 } else { self.fighter_cfgs[i].config.dash_frames };
                let dash_speed = self.fighter_cfgs[i].config.dash_speed;
                // std_dash0: the cast is f2. Motion starts at f4, slows at f27 and stops.
                let speed = if measured {
                    match self.fighters[i].state_frame {
                        2..=24 => 9.225,
                        25 => 4.6125,
                        _ => 0.0,
                    }
                } else { dash_speed };
                self.fighters[i].vx = self.fighters[i].dash_dir * speed;
                // Dash can be attack-canceled after frame 4
                if self.fighters[i].state_frame >= 4 && self.try_start_move(i, act, false) {
                    return;
                }
                if self.fighters[i].state_frame >= dash_frames {
                    self.fighters[i].state = if self.fighters[i].on_ground {
                        FighterStateKind::Idle
                    } else {
                        FighterStateKind::Jump
                    };
                    self.fighters[i].state_frame = 0;
                    self.fighters[i].vx *= 0.45;
                }
                return;
            }
            FighterStateKind::Attack => {
                // Sasuke spends the gauge as the counter window opens, even on a miss.
                if self.fighter_cfgs[i].config.id == "sasuke"
                    && self.character_move(i).is_some_and(|m| m.id == "skill_special_down"
                        && self.fighters[i].state_frame == m.counter_frames[0])
                {
                    self.fighters[i].stamina = 0.0;
                    self.fighters[i].stamina_overload = true;
                    self.fighters[i].stamina_delay = self.rules.fps * 4 / 5;
                }
                if self.character_action(i, act, prev) { return; }
                let m_idx = match self.fighters[i].current_move_idx {
                    Some(idx) => idx,
                    None => {
                        self.fighters[i].state = FighterStateKind::Idle;
                        self.fighters[i].state_frame = 0;
                        return;
                    }
                };
                // Check move cancel on hit / block
                let sf = self.fighters[i].state_frame;
                let (total_frames, move_vx, move_vy, ms, me, inv_s, inv_e, cancel_s, cancel_e) = {
                    let spec = &self.fighter_cfgs[i].moves[m_idx].spec;
                    (
                        spec.total_frames,
                        spec.move_vx,
                        spec.move_vy,
                        spec.move_start_frame,
                        spec.move_end_frame,
                        spec.invuln_frames[0],
                        spec.invuln_frames[1],
                        spec.cancel_window[0],
                        spec.cancel_window[1],
                    )
                };

                if inv_e > 0 && sf >= inv_s && sf <= inv_e {
                    self.fighters[i].invuln_frames = self.fighters[i].invuln_frames.max(1);
                }

                // Try cancel into chained move
                if cancel_e > 0
                    && sf >= cancel_s
                    && sf <= cancel_e
                    && (self.fighters[i].move_has_hit || self.fighters[i].move_was_blocked)
                {
                    if let Some(target_idx) = self.resolve_cancel_target(i, m_idx, act) {
                        if self.can_pay_move_cost(i, target_idx) {
                            self.enter_move(i, target_idx);
                            return;
                        }
                    }
                }

                // Apply move velocity window
                if me > 0 && sf >= ms && sf <= me {
                    self.fighters[i].vx = self.fighters[i].facing * move_vx;
                    if move_vy != 0.0 && sf == ms {
                        self.fighters[i].vy = move_vy;
                        if move_vy > 0.0 {
                            self.fighters[i].on_ground = false;
                        }
                    }
                } else if self.fighters[i].on_ground {
                    self.fighters[i].vx *= 0.65;
                }

                // End of move
                if sf >= total_frames {
                    self.fighters[i].current_move_idx = None;
                    self.fighters[i].move_has_hit = false;
                    self.fighters[i].move_was_blocked = false;
                    self.fighters[i].state = if self.fighters[i].on_ground {
                        FighterStateKind::Idle
                    } else {
                        FighterStateKind::Jump
                    };
                    self.fighters[i].state_frame = 0;
                }
                return;
            }
            FighterStateKind::Guard if act == Action::Dash && self.fighters[i].ghost_dash_window > 0
                && !self.fighters[i].stamina_overload => {
                self.start_dash(i, self.fighters[i].facing);
            }
            FighterStateKind::Guard if act != Action::Guard && self.rules.guard_release_frames > 0 => {
                // The release frame is explicitly vulnerable, not an invisible extra block.
                self.fighters[i].state = FighterStateKind::Idle;
                self.fighters[i].state_frame = 0;
                self.fighters[i].guard_release_left = self.rules.guard_release_frames - 1;
            }
            FighterStateKind::Idle
            | FighterStateKind::Walk
            | FighterStateKind::Jump
            | FighterStateKind::Guard => {
                // Free actionable states
                self.try_start_action_from_neutral(i, act);
            }
        }
    }

    fn try_start_action_from_neutral(&mut self, i: usize, act: Action) -> bool {
        // First check attack/special moves
        if self.try_start_move(i, act, false) {
            return true;
        }
        let walk_speed = self.fighter_cfgs[i].config.walk_speed;
        let air_drift = self.fighter_cfgs[i].config.air_drift_speed;
        let jump_vel = self.fighter_cfgs[i].config.jump_velocity;

        match act {
            Action::MoveLeft => {
                self.fighters[i].facing = -1.0;
                if self.fighters[i].on_ground {
                    self.fighters[i].vx = -walk_speed;
                    self.fighters[i].state = FighterStateKind::Walk;
                } else {
                    self.fighters[i].vx = -air_drift;
                    self.fighters[i].state = FighterStateKind::Jump;
                }
                true
            }
            Action::MoveRight => {
                self.fighters[i].facing = 1.0;
                if self.fighters[i].on_ground {
                    self.fighters[i].vx = walk_speed;
                    self.fighters[i].state = FighterStateKind::Walk;
                } else {
                    self.fighters[i].vx = air_drift;
                    self.fighters[i].state = FighterStateKind::Jump;
                }
                true
            }
            Action::Jump => {
                if self.fighters[i].jumps_left > 0 {
                    self.fighters[i].jumps_left -= 1;
                    self.fighters[i].rise_age = None;
                    self.fighters[i].ghost_diving = false;
                    self.fighters[i].vy = jump_vel;
                    self.fighters[i].on_ground = false;
                    self.fighters[i].state = FighterStateKind::Jump;
                    self.fighters[i].state_frame = 0;
                    true
                } else {
                    false
                }
            }
            Action::JumpDown => {
                if self.fighters[i].on_ground && self.fighters[i].y > self.map.floor_y + 1.0 {
                    self.fighters[i].drop_through_timer = 10;
                    self.fighters[i].on_ground = false;
                    self.fighters[i].vy = -4.5;
                    self.fighters[i].state = FighterStateKind::Jump;
                    self.fighters[i].state_frame = 0;
                    true
                } else {
                    false
                }
            }
            Action::Guard => {
                if self.fighters[i].on_ground {
                    // Track a side change only while shield is held. Use the same delayed
                    // enemy position available to this policy, never turn from hidden input.
                    let visible_x = self.delay_buffer.front().map(|s| s.fighters[1 - i].x).unwrap_or(self.fighters[i].x);
                    let side = (visible_x - self.fighters[i].x).signum();
                    let f = &mut self.fighters[i];
                    if f.state != FighterStateKind::Guard { f.state_frame = 0; }
                    else if f.guard_side != 0.0 && side != 0.0 && side != f.guard_side { f.facing = side; }
                    f.guard_side = side;
                    f.vx *= 0.4;
                    f.state = FighterStateKind::Guard;
                    true
                } else {
                    false
                }
            }
            Action::Dash => {
                if !self.fighters[i].stamina_overload {
                    let dir = self.fighters[i].facing;
                    self.start_dash(i, dir);
                    true
                } else {
                    false
                }
            }
            _ => {
                if self.fighters[i].on_ground {
                    self.fighters[i].vx *= 0.5;
                    if self.fighters[i].vx.abs() < 0.2 {
                        self.fighters[i].vx = 0.0;
                    }
                    self.fighters[i].state = FighterStateKind::Idle;
                }
                false
            }
        }
    }

    fn start_dash(&mut self, i: usize, dir: f32) {
        self.spend_stamina(i, self.rules.dash_stamina_cost);
        self.fighters[i].dash_dir = dir;
        self.fighters[i].facing = dir;
        let measured = self.fighters[i].on_ground && self.fighter_cfgs[i].config.id == "ichigo";
        self.fighters[i].vx = if measured { 0.0 } else { dir * self.fighter_cfgs[i].config.dash_speed };
        if !self.fighters[i].on_ground {
            self.fighters[i].vy = self.fighters[i].vy.max(0.0);
        }
        self.fighters[i].state = FighterStateKind::Dash;
        self.fighters[i].state_frame = 0;
        self.fighters[i].invuln_frames = self
            .fighters[i]
            .invuln_frames
            .max(if measured { 23 } else { self.fighter_cfgs[i].config.dash_invuln_frames });
    }

    fn action_to_move_name(&self, act: Action, on_ground: bool, current_move: Option<&str>) -> Option<&'static str> {
        match act {
            Action::Attack => {
                if !on_ground {
                    Some("air_attack")
                } else {
                    match current_move {
                        Some("attack_1") => Some("attack_2"),
                        Some("attack_2") => Some("attack_3"),
                        Some("attack_3") => Some("z_attack_4"),
                        _ => Some("attack_1"),
                    }
                }
            }
            Action::SkillDown => Some("skill_down"),
            Action::SkillUp => Some("skill_up"),
            Action::Ranged => Some(if on_ground { "ranged" } else { "air_ranged" }),
            Action::SkillSpecialDown => Some("skill_special_down"),
            Action::SkillSpecialUp => Some("skill_special_up"),
            Action::Throw => Some("throw"),
            Action::ThrowSkill => Some("throw_skill"),
            Action::Bisha => Some(if on_ground { "bisha" } else { "air_bisha" }),
            Action::BishaUp => Some("bisha_up"),
            Action::BishaSuper => Some("bisha_super"),
            _ => None,
        }
    }

    fn resolve_cancel_target(&self, i: usize, current_idx: usize, act: Action) -> Option<usize> {
        let cur_name = self.fighter_cfgs[i].moves[current_idx].spec.id.as_str();
        let next_name = self.action_to_move_name(act, self.fighters[i].on_ground, Some(cur_name))?;
        let next_idx = self.fighter_cfgs[i].move_idx(next_name)?;
        let cm = &self.fighter_cfgs[i].moves[current_idx];
        let allowed = if self.fighters[i].move_has_hit {
            cm.cancel_hit_indices.contains(&next_idx)
        } else {
            cm.cancel_block_indices.contains(&next_idx)
        };
        if allowed {
            Some(next_idx)
        } else {
            None
        }
    }

    fn can_pay_move_cost(&self, i: usize, move_idx: usize) -> bool {
        let spec = &self.fighter_cfgs[i].moves[move_idx].spec;
        if !spec.enabled {
            return false;
        }
        let f = &self.fighters[i];
        if spec.ground_only && !f.on_ground {
            return false;
        }
        if spec.air_only && f.on_ground {
            return false;
        }
        f.qi >= spec.qi_cost && f.stamina >= spec.stamina_cost
    }

    fn try_start_move(&mut self, i: usize, act: Action, _from_cancel: bool) -> bool {
        let name = match self.action_to_move_name(act, self.fighters[i].on_ground, None) {
            Some(n) => n,
            None => return false,
        };
        let move_idx = match self.fighter_cfgs[i].move_idx(name) {
            Some(idx) => idx,
            None => return false,
        };
        if !self.can_pay_move_cost(i, move_idx) {
            return false;
        }
        self.enter_move(i, move_idx);
        true
    }

    fn enter_move(&mut self, i: usize, move_idx: usize) {
        let (qi_cost, qi_gain_cast, stam_cost, inv_s, inv_e) = {
            let spec = &self.fighter_cfgs[i].moves[move_idx].spec;
            (
                spec.qi_cost,
                spec.qi_gain_cast,
                spec.stamina_cost,
                spec.invuln_frames[0],
                spec.invuln_frames[1],
            )
        };
        self.fighters[i].cast_id += 1;
        self.fighters[i].melee_contact = false;
        self.fighters[i].cast_hits_dealt = 0;
        let qi_cost = self.character_cast_cost(i, move_idx, qi_cost);
        if qi_cost > 0.0 {
            self.fighters[i].qi = (self.fighters[i].qi - qi_cost).max(0.0);
        }
        // Real 3.8.8.6 measured: casting active non-bisha skills grants +5.0 qi immediately (even on whiff).
        if qi_gain_cast > 0.0 && self.fighters[1 - i].ghost_chain_count == 0 {
            self.fighters[i].qi = (self.fighters[i].qi + qi_gain_cast).min(self.rules.max_qi);
        }
        if stam_cost > 0.0 {
            self.spend_stamina(i, stam_cost);
        }
        self.fighters[i].state = FighterStateKind::Attack;
        self.fighters[i].state_frame = 0;
        self.fighters[i].current_move_idx = Some(move_idx);
        self.fighters[i].move_has_hit = false;
        self.fighters[i].move_was_blocked = false;
        self.fighters[i].last_hit_frame = 0;
        // Frame-1 startup invulnerability takes effect immediately upon activation
        if inv_e > 0 && inv_s <= 1 {
            self.fighters[i].invuln_frames = self.fighters[i].invuln_frames.max(1);
        }
    }

    fn spawn_move_projectiles(&mut self, i: usize) {
        if self.fighters[i].state != FighterStateKind::Attack {
            return;
        }
        let m_idx = match self.fighters[i].current_move_idx {
            Some(idx) => idx,
            None => return,
        };
        let sf = self.fighters[i].state_frame;
        let facing = self.fighters[i].facing;
        let fx = self.fighters[i].x;
        let fy = self.fighters[i].y;

        let to_spawn: Vec<_> = self.fighter_cfgs[i].moves[m_idx]
            .spec
            .projectiles
            .iter()
            .filter(|ps| ps.spawn_frame == sf)
            .cloned()
            .collect();

        for ps in to_spawn {
            let id = self.next_proj_id;
            self.next_proj_id += 1;
            let (vx, vy) = self.character_velocity(i, &ps);
            let hurt_type = ps.effective_hurt_type();
            let hp_max = if ps.bullet_hp > 0.0 {
                ps.bullet_hp
            } else if ps.is_super {
                500.0
            } else {
                100.0
            };
            self.projectiles.push(ProjectileRuntime {
                id,
                owner: i,
                source_move: m_idx,
                source_cast: self.fighters[i].cast_id,
                x: fx + ps.ox * facing,
                y: fy + ps.oy,
                vx: vx * facing,
                vy,
                w: ps.w,
                h: ps.h,
                ttl: ps.ttl,
                damage: ps.damage,
                hitstun: ps.hitstun,
                blockstun: ps.blockstun,
                guard_damage: ps.guard_damage,
                knockback_x: ps.knockback_x,
                knockback_y: ps.knockback_y,
                qi_gain_hit: ps.qi_gain_hit,
                qi_gain_block: ps.qi_gain_block,
                hit_damages: ps.hit_damages,
                breaks_guard: ps.breaks_guard || ps.strong_guard_break,
                breaks_guard_from_hit: ps.breaks_guard_from_hit,
                strong_guard_break: ps.strong_guard_break,
                anti_guard: ps.anti_guard,
                is_knockdown: ps.is_knockdown,
                hurt_type,
                direct_down_frames: ps.direct_down_frames,
                no_escape: ps.no_escape,
                is_super: ps.is_super,
                piercing: ps.piercing,
                hit_interval: ps.hit_interval,
                max_hits: ps.max_hits,
                hits_landed: 0,
                last_hit_frame: 0,
                hit_vx: ps.hit_vx,
                hit_vy: ps.hit_vy,
                hp: hp_max,
                hp_max,
                has_hit_target: false,
                color: ps.color,
                alive: true,
            });
        }
    }

    fn integrate_physics(&mut self, i: usize, events: &mut Vec<String>) {
        // Mirror coordinates at arena scale can differ by several f32 ULPs.
        // Use the same subpixel tolerance for landing and walking off a ledge.
        const EDGE_EPS: f32 = 0.001;
        let prev_y = self.fighters[i].y;
        let margin = self.fighter_cfgs[i].config.body_width * 0.5 + 4.0;

        // Horizontal friction during hitstun / blockstun / knockdown (3.7 HURT/FLY/FLOOR damping)
        match self.fighters[i].state {
            FighterStateKind::Hitstun
            | FighterStateKind::Blockstun
            | FighterStateKind::GuardBreak => {
                if self.fighters[i].on_ground {
                    self.fighters[i].vx *= 0.80;
                } else {
                    self.fighters[i].vx *= 0.96;
                }
            }
            FighterStateKind::Knockdown => {
                if self.fighters[i].knockdown_phase == KnockdownPhase::AirFly {
                    self.fighters[i].hurt_y_max = self.fighters[i].hurt_y_max.max(self.fighters[i].y);
                    self.fighters[i].vx *= 0.985;
                } else if self.fighters[i].on_ground {
                    self.fighters[i].vx *= if self.fighters[i].is_heavy_down { 0.70 } else { 0.78 };
                } else {
                    self.fighters[i].vx *= 0.96;
                }
            }
            _ => {}
        }

        // Use only the observed uninterrupted part of std_rise. Air launches,
        // other fighters and cancels retain their own physics.
        let f = &mut self.fighters[i];
        if !f.ghost_landing_lag || !matches!(f.state, FighterStateKind::GhostStep | FighterStateKind::Jump)
        {
            f.rise_age = None;
            f.ghost_diving = false;
        }
        if let Some(age) = f.rise_age {
            // The last sample is f54 (age 52). Use ordinary gravity beyond it.
            f.rise_age = (age < 52).then_some(age + 1);
            f.vy = match age {
                0 => { f.vy = 6.0; return; }
                1..=23 => 6.0 - (age - 1) as f32 * 0.05,
                24..=33 => (33 - age) as f32 * 0.49,
                _ => (-0.3 * (age - 33) as f32).max(self.rules.max_fall_speed),
            };
        } else if !f.ghost_diving && !self.fighters[i].on_ground
            && self.fighters[i].state != FighterStateKind::Dash
            && self.fighters[i].state != FighterStateKind::ReiatsuBurst
        {
            self.fighters[i].vy =
                (self.fighters[i].vy - self.rules.gravity).max(self.rules.max_fall_speed);
        }

        let new_x = (self.fighters[i].x + self.fighters[i].vx)
            .clamp(margin, self.map.width - margin);
        let new_y = (self.fighters[i].y + self.fighters[i].vy).min(self.map.ceiling_y);

        self.fighters[i].x = new_x;

        // Check one-way platform landing (3.7 NO_TOUCH_BAN_ON_VECY: heavy downward launches fall through platforms)
        let mut landed = false;
        let mut land_y = self.map.floor_y;
        let heavy_fall_through = self.fighters[i].state == FighterStateKind::Knockdown
            && self.fighters[i].is_heavy_down;

        if self.fighters[i].vy <= 0.0
            && self.fighters[i].drop_through_timer == 0
            && !heavy_fall_through
        {
            for plat in &self.map.platforms {
                if new_x >= plat.x_min - EDGE_EPS
                    && new_x <= plat.x_max + EDGE_EPS
                    && prev_y >= plat.y - 1.0
                    && new_y <= plat.y
                {
                    landed = true;
                    land_y = plat.y;
                    break;
                }
            }
        }

        if !landed && new_y <= self.map.floor_y {
            landed = true;
            land_y = self.map.floor_y;
        }

        if landed {
            if self.fighters[i].state == FighterStateKind::Knockdown {
                match self.fighters[i].knockdown_phase {
                    KnockdownPhase::AirFly => {
                        let ready_to_land = self.fighters[i].hurt_fly_min_frames == 0
                            || (self.fighters[i].is_heavy_down && self.fighters[i].vy < 0.0);
                        if ready_to_land {
                            if self.fighters[i].is_heavy_down || self.fighters[i].knockdown_protected {
                                self.fighters[i].y = land_y;
                                self.fighters[i].vy = 0.0;
                                self.fighters[i].on_ground = true;
                                self.fighters[i].jumps_left = FighterRuntime::FULL_JUMPS;
                                self.fighters[i].vx *= 0.45;
                                self.fighters[i].knockdown_phase = KnockdownPhase::Lie;
                                self.fighters[i].lie_frames_remaining = if self.fighters[i].is_heavy_down {
                                    self.rules.knockdown_frames_heavy
                                } else {
                                    self.rules.knockdown_frames
                                };
                                self.fighters[i].fast_wakeup_window = 0;
                                self.fighters[i].state_frame = 0;
                                if self.fighters[i].is_heavy_down {
                                    events.push(format!("p{}_heavy_slam", i + 1));
                                }
                            } else {
                                // 3.7 FighterMC.renderHurtFly -> HURT_FLY_TAN bounce!
                                let fall_h = (self.fighters[i].hurt_y_max - land_y).max(0.0);
                                let bounce_vy = (fall_h * 0.045)
                                    .clamp(self.rules.bounce_vy_min, self.rules.bounce_vy_max);
                                self.fighters[i].y = land_y;
                                self.fighters[i].vy = bounce_vy;
                                self.fighters[i].on_ground = false;
                                self.fighters[i].vx *= 0.65;
                                self.fighters[i].knockdown_phase = KnockdownPhase::Bounce;
                                self.fighters[i].fast_wakeup_window = self.rules.fast_wakeup_window_frames;
                                self.fighters[i].state_frame = 0;
                                events.push(format!("p{}_floor_bounce", i + 1));
                            }
                        } else {
                            self.fighters[i].y = land_y;
                            if self.fighters[i].vy < 0.0 {
                                self.fighters[i].vy = 0.0;
                            }
                        }
                    }
                    KnockdownPhase::Bounce => {
                        if self.fighters[i].state_frame >= 2 {
                            self.fighters[i].y = land_y;
                            self.fighters[i].vy = 0.0;
                            self.fighters[i].on_ground = true;
                            self.fighters[i].jumps_left = FighterRuntime::FULL_JUMPS;
                            self.fighters[i].vx *= 0.5;
                            self.fighters[i].knockdown_phase = KnockdownPhase::Lie;
                            self.fighters[i].lie_frames_remaining = self.rules.knockdown_frames;
                            self.fighters[i].state_frame = 0;
                        } else {
                            self.fighters[i].y = land_y;
                        }
                    }
                    KnockdownPhase::Lie | KnockdownPhase::None => {
                        self.fighters[i].y = land_y;
                        self.fighters[i].vy = 0.0;
                        self.fighters[i].on_ground = true;
                        self.fighters[i].jumps_left = FighterRuntime::FULL_JUMPS;
                        if self.fighters[i].knockdown_phase == KnockdownPhase::Lie
                            && self.fighters[i].lie_frames_remaining == 0
                        {
                            self.fighters[i].lie_frames_remaining = self.rules.knockdown_frames;
                        }
                    }
                }
            } else {
                self.fighters[i].y = land_y;
                self.fighters[i].vy = 0.0;
                if !self.fighters[i].on_ground {
                    self.fighters[i].on_ground = true;
                    self.fighters[i].jumps_left = FighterRuntime::FULL_JUMPS;
                    let ghost_landing = self.fighters[i].ghost_landing_lag;
                    self.fighters[i].ghost_landing_lag = false;
                    self.fighters[i].rise_age = None;
                    self.fighters[i].ghost_diving = false;
                    // Cancel ordinary air-only moves upon landing, but let air bisha finish active frames (3.7 !touchFloorBreakAct)
                    if self.fighters[i].state == FighterStateKind::Attack {
                        if let Some(m_idx) = self.fighters[i].current_move_idx {
                            let spec = &self.fighter_cfgs[i].moves[m_idx].spec;
                            let is_active_air_bisha = spec.qi_cost >= self.rules.bisha_qi_cost
                                && self.fighters[i].state_frame < spec.startup + spec.active;
                            if spec.air_only && !is_active_air_bisha {
                                self.fighters[i].current_move_idx = None;
                                self.fighters[i].state = FighterStateKind::Idle;
                                self.fighters[i].state_frame = 0;
                            }
                        }
                    } else if self.fighters[i].state == FighterStateKind::Jump {
                        self.fighters[i].state = FighterStateKind::Idle;
                        self.fighters[i].state_frame = 0;
                    }
                    if ghost_landing { self.fighters[i].invuln_frames = 0; }
                    if ghost_landing && matches!(self.fighters[i].state, FighterStateKind::Idle | FighterStateKind::Jump | FighterStateKind::GhostStep) {
                        self.fighters[i].state = FighterStateKind::GhostStep;
                        self.fighters[i].state_frame = 0;
                        self.fighters[i].vx = 0.0;
                    }
                }
            }
        } else {
            self.fighters[i].y = new_y;
            if self.fighters[i].state == FighterStateKind::Knockdown
                && self.fighters[i].knockdown_phase == KnockdownPhase::AirFly
            {
                self.fighters[i].hurt_y_max = self.fighters[i].hurt_y_max.max(new_y);
            }
            // Walked off platform edge?
            if self.fighters[i].on_ground && new_y > self.map.floor_y + 1.0 {
                let on_any_plat = self.map.platforms.iter().any(|p| {
                    new_x >= p.x_min - EDGE_EPS && new_x <= p.x_max + EDGE_EPS && (new_y - p.y).abs() < 2.0
                });
                if !on_any_plat {
                    self.fighters[i].on_ground = false;
                }
            }
        }
        if self.fighters[i].state == FighterStateKind::Guard && !self.fighters[i].on_ground {
            self.fighters[i].state = FighterStateKind::Jump;
            self.fighters[i].state_frame = 0;
            self.fighters[i].guard_side = 0.0;
        }
    }

    fn resolve_body_push(&mut self, before: [f32; 2]) {
        let [a, b] = &self.fighters;
        let skip = |f: &FighterRuntime| matches!(f.state, FighterStateKind::GhostStep | FighterStateKind::Substitution | FighterStateKind::Dash);
        if skip(a) || skip(b) { self.air_back_cross = false; return; }
        let dx = b.x - a.x;
        let old_dx = before[1] - before[0];
        let min_d = self.rules.body_push_min_dist;
        let vertical_overlap = a.y < b.y + self.fighter_cfgs[1].config.body_height
            && b.y < a.y + self.fighter_cfgs[0].config.body_height;
        let airborne = !a.on_ground || !b.on_ground;
        let free_air_move = |f: &FighterRuntime| !f.on_ground && f.state == FighterStateKind::Jump;
        if !vertical_overlap || (dx.abs() >= min_d && dx * old_dx >= 0.0) {
            self.air_back_cross = false; return;
        }
        if airborne {
            if !free_air_move(a) && !free_air_move(b) { return; }
            let approaches_back = |me: usize, other: usize| {
                let f = &self.fighters[me];
                let side = before[me] - before[other];
                free_air_move(f) && side * self.fighters[other].facing < 0.0 && side * f.vx < 0.0
            };
            if self.air_back_cross || approaches_back(0,1) || approaches_back(1,0) {
                self.air_back_cross = true; return;
            }
        } else { self.air_back_cross = false; }
        // Resolve against the side at the start of integration rather than letting a
        // fast mover tunnel and pushing the actors farther apart on the wrong sides.
        let sign = if old_dx > 0.0 { 1.0 } else if old_dx < 0.0 { -1.0 } else if dx >= 0.0 { 1.0 } else { -1.0 };
        let mid = (a.x + b.x) * 0.5;
        let m0 = self.fighter_cfgs[0].config.body_width * 0.5 + 4.0;
        let m1 = self.fighter_cfgs[1].config.body_width * 0.5 + 4.0;
        let lo = (m0 + sign * min_d * 0.5).max(m1 - sign * min_d * 0.5);
        let hi = (self.map.width - m0 + sign * min_d * 0.5).min(self.map.width - m1 - sign * min_d * 0.5);
        if lo <= hi {
            let center = mid.clamp(lo, hi);
            self.fighters[0].x = center - sign * min_d * 0.5;
            self.fighters[1].x = center + sign * min_d * 0.5;
        }
    }

    fn update_projectiles_and_deflects(&mut self, events: &mut Vec<String>) {
        // Move projectiles & expire off-screen
        for p in &mut self.projectiles {
            if !p.alive {
                continue;
            }
            p.x += p.vx;
            p.y += p.vy;
            if p.ttl == 0
                || p.x < -200.0
                || p.x > self.map.width + 200.0
                || p.y < -80.0
                || p.y > self.map.ceiling_y + 120.0
            {
                p.alive = false;
            } else {
                p.ttl -= 1;
            }
        }

        // Sword / attack projectile deflection (e.g. Sasuke Kusanagi attacks!)
        for attacker in 0..2 {
            if self.fighters[attacker].state != FighterStateKind::Attack {
                continue;
            }
            let m_idx = match self.fighters[attacker].current_move_idx {
                Some(idx) => idx,
                None => continue,
            };
            if !self.fighter_cfgs[attacker].moves[m_idx].spec.deflects_projectiles {
                continue;
            }
            if let Some(hb) = self.fighters[attacker].active_hitbox(&self.fighter_cfgs[attacker]) {
                for p in &mut self.projectiles {
                    if p.alive && p.owner != attacker && !p.is_super && hb.intersects(&p.aabb()) {
                        p.alive = false;
                        events.push(format!("p{}_deflect_proj", attacker + 1));
                    }
                }
            }
        }

        // Projectile-vs-Projectile clash (non-super cancels non-super)
        let n = self.projectiles.len();
        for a in 0..n {
            if !self.projectiles[a].alive {
                continue;
            }
            for b in (a + 1)..n {
                // A spent projectile cannot clash again in this frame. Supers
                // which survived a clash can still clear further normal shots.
                if !self.projectiles[a].alive {
                    break;
                }
                if !self.projectiles[b].alive
                    || self.projectiles[a].owner == self.projectiles[b].owner
                {
                    continue;
                }
                if self.projectiles[a].aabb().intersects(&self.projectiles[b].aabb()) {
                    let a_super = self.projectiles[a].is_super;
                    let b_super = self.projectiles[b].is_super;
                    if !a_super && !b_super {
                        let dmg_a = self.projectiles[b].hp_max;
                        let dmg_b = self.projectiles[a].hp_max;
                        self.projectiles[a].hp -= dmg_a;
                        self.projectiles[b].hp -= dmg_b;
                        if self.projectiles[a].hp <= 0.0 {
                            self.projectiles[a].alive = false;
                        }
                        if self.projectiles[b].hp <= 0.0 {
                            self.projectiles[b].alive = false;
                        }
                        events.push("proj_clash".to_string());
                    } else if a_super && !b_super {
                        self.projectiles[b].alive = false;
                    } else if b_super && !a_super {
                        self.projectiles[a].alive = false;
                    }
                }
            }
        }

        self.projectiles.retain(|p| p.alive);
    }

    fn collect_hits(&mut self) -> Vec<PendingHit> {
        let mut hits = Vec::new();
        let hurtboxes = [
            self.fighters[0].hurtbox(&self.fighter_cfgs[0]),
            self.fighters[1].hurtbox(&self.fighter_cfgs[1]),
        ];

        // Melee hits
        for attacker in 0..2 {
            let defender = 1 - attacker;
            if !self.fighters[defender].can_receive_hit() { continue; }
            if self.fighters[attacker].state != FighterStateKind::Attack {
                continue;
            }
            let m_idx = match self.fighters[attacker].current_move_idx {
                Some(idx) => idx,
                None => continue,
            };
            let spec = &self.fighter_cfgs[attacker].moves[m_idx].spec;
            let sf = self.fighters[attacker].state_frame;
            let expected_max_hits = if spec.max_hits > 0 {
                spec.max_hits
            } else if spec.hit_interval > 0 {
                (spec.active.saturating_sub(1) / spec.hit_interval) + 1
            } else {
                1
            };
            // Check single-hit vs multi-hit interval & max_hits cap
            let dealt = self.fighters[attacker].cast_hits_dealt;
            // The grab must connect before any timed throw follow-ups can fire.
            // Guarded Sasuke super ends after its two opening contacts.
            if spec.id == "bisha_super" && self.fighter_cfgs[attacker].config.id == "sasuke"
                && self.fighters[attacker].move_was_blocked && dealt >= 2 { continue; }
            let bound = spec.is_throw && !spec.throw_intervals.is_empty() && dealt > 0;
            let can_hit_now = if bound {
                spec.throw_intervals.get(dealt as usize - 1).is_some_and(|&interval|
                    sf == self.fighters[attacker].last_hit_frame + interval
                    && self.fighters[defender].state == FighterStateKind::Hitstun
                    && self.fighters[defender].combo_escape_locked)
            } else if spec.hit_interval > 0 {
                self.fighters[attacker].cast_hits_dealt < expected_max_hits
                    && (self.fighters[attacker].last_hit_frame == 0
                        || sf >= self.fighters[attacker].last_hit_frame + spec.hit_interval)
            } else {
                !self.fighters[attacker].melee_contact
            };
            if !can_hit_now {
                continue;
            }
            // Throw is deliberately a whiffable attack intent. Startup and policy
            // masks do not consult live enemy state; only actual contact resolves a grab.
            if spec.is_throw && !bound && (!self.fighters[defender].on_ground
                || self.fighters[defender].state == FighterStateKind::Hitstun
                || (self.fighters[defender].x - self.fighters[attacker].x) * self.fighters[attacker].facing <= 0.0) {
                continue;
            }
            let contact_box = if bound { Some(hurtboxes[defender]) } else {
                self.fighters[attacker].active_hitbox(&self.fighter_cfgs[attacker])
            };
            if let Some(hb) = contact_box {
                if hb.intersects(&hurtboxes[defender]) {
                    let is_bisha = spec.qi_cost >= self.rules.bisha_qi_cost;
                    let dealt = self.fighters[attacker].cast_hits_dealt;
                    // For multi-hit moves, hold opponent in Hitstun on intermediate hits and
                    // deliver full knockback/knockdown ONLY on the final hit (never prematurely on hit 1).
                    let is_final_hit = (dealt + 1 >= expected_max_hits)
                        || (spec.hit_interval > 0
                            && dealt > 0
                            && sf + spec.hit_interval >= spec.startup + spec.active);
                    let is_intermediate_multihit = expected_max_hits > 1 && !is_final_hit;
                    let kb_x = if is_intermediate_multihit {
                        spec.knockback_x * 0.18
                    } else {
                        spec.knockback_x
                    };
                    let kb_y = if is_intermediate_multihit {
                        if spec.move_vy > 0.5 {
                            spec.move_vy * 0.65
                        } else {
                            spec.knockback_y * 0.15
                        }
                    } else {
                        spec.knockback_y
                    };
                    let hurt_type = if is_intermediate_multihit {
                        HurtType::Normal
                    } else {
                        spec.effective_hurt_type()
                    };
                    let gap_override = if spec.hit_interval > 0 {
                        Some(spec.hit_interval.min(self.rules.hurt_gap_frames))
                    } else {
                        None
                    };
                    let hit_idx = self.fighters[attacker].cast_hits_dealt as usize;
                    let hit_num = self.fighters[attacker].cast_hits_dealt + 1;
                    let hit_dmg = if !spec.hit_damages.is_empty() {
                        spec.hit_damages[hit_idx.min(spec.hit_damages.len() - 1)]
                    } else {
                        spec.damage
                    };
                    let hit_brk = spec.strong_guard_break
                        || (spec.breaks_guard
                            && (spec.breaks_guard_from_hit == 0 || hit_num >= spec.breaks_guard_from_hit));
                    hits.push(PendingHit {
                        target_idx: defender,
                        attacker_idx: attacker,
                        source_move: m_idx,
                        source_cast: self.fighters[attacker].cast_id,
                        source_x: self.fighters[attacker].x,
                        source_vx: self.fighters[attacker].facing,
                        is_projectile: false,
                        projectile_id: None,
                        damage: hit_dmg,
                        hitstun: spec.throw_intervals.get(hit_idx).map_or(spec.hitstun, |gap| gap + 2),
                        blockstun: spec.blockstun,
                        guard_damage: spec.guard_damage,
                        knockback_x: if spec.is_throw && !is_final_hit { 0.0 } else { kb_x },
                        knockback_y: if spec.is_throw && !is_final_hit { 0.0 } else { kb_y },
                        breaks_guard: hit_brk,
                        strong_guard_break: spec.strong_guard_break,
                        anti_guard: spec.anti_guard,
                        is_throw: spec.is_throw,
                        hurt_type,
                        direct_down_frames: spec.direct_down_frames,
                        is_intermediate_multihit,
                        hit_pull_x: spec.hit_pull_x,
                        hitbox_center_x: (hb.x1 + hb.x2) * 0.5,
                        hit_gap_override: gap_override,
                        no_escape: spec.no_escape,
                        is_bisha_or_super: is_bisha,
                        attacker_facing: self.fighters[attacker].facing,
                    });
                }
            }
        }

        // Projectile hits (3.7 Bullet multi-hit support via max_hits + hit_interval)
        for p in &self.projectiles {
            if !p.alive {
                continue;
            }
            if p.max_hits > 0 && p.hits_landed >= p.max_hits {
                continue;
            }
            if p.max_hits == 1 && p.has_hit_target {
                continue;
            }
            if p.last_hit_frame > 0 && self.frame < p.last_hit_frame + p.hit_interval.max(1) {
                continue;
            }
            let defender = 1 - p.owner;
            if !self.fighters[defender].can_receive_hit() { continue; }
            if p.aabb().intersects(&hurtboxes[defender]) {
                let is_final_hit = p.max_hits > 0 && (p.hits_landed + 1 >= p.max_hits);
                let is_intermediate_multihit = (p.max_hits == 0 || p.max_hits > 1) && !is_final_hit;
                let kb_x = if is_intermediate_multihit {
                    p.knockback_x * 0.22
                } else {
                    p.knockback_x
                };
                let kb_y = if is_intermediate_multihit {
                    p.knockback_y * 0.15
                } else {
                    p.knockback_y
                };
                let hurt_type = if is_intermediate_multihit {
                    HurtType::Normal
                } else {
                    p.hurt_type
                };
                let gap_override = if p.hit_interval > 0 {
                    Some(p.hit_interval.min(self.rules.hurt_gap_frames))
                } else {
                    None
                };
                let hit_idx = p.hits_landed as usize;
                let hit_num = p.hits_landed + 1;
                let hit_dmg = if !p.hit_damages.is_empty() {
                    p.hit_damages[hit_idx.min(p.hit_damages.len() - 1)]
                } else {
                    p.damage
                };
                let hit_brk = p.strong_guard_break
                    || (p.breaks_guard
                        && (p.breaks_guard_from_hit == 0 || hit_num >= p.breaks_guard_from_hit));
                hits.push(PendingHit {
                    target_idx: defender,
                    attacker_idx: p.owner,
                    source_move: p.source_move,
                    source_cast: p.source_cast,
                    source_x: p.x,
                    source_vx: p.vx,
                    is_projectile: true,
                    projectile_id: Some(p.id),
                    damage: hit_dmg,
                    hitstun: p.hitstun,
                    blockstun: p.blockstun,
                    guard_damage: p.guard_damage,
                    knockback_x: kb_x,
                    knockback_y: kb_y,
                    breaks_guard: hit_brk,
                    strong_guard_break: p.strong_guard_break,
                    anti_guard: p.anti_guard,
                    is_throw: false,
                    hurt_type,
                    direct_down_frames: p.direct_down_frames,
                    is_intermediate_multihit,
                    hit_pull_x: 0.0,
                    hitbox_center_x: p.x,
                    hit_gap_override: gap_override,
                    no_escape: p.no_escape,
                    is_bisha_or_super: p.is_super || self.fighter_cfgs[p.owner].moves[p.source_move].spec.qi_cost >= self.rules.bisha_qi_cost,
                    attacker_facing: if p.vx >= 0.0 { 1.0 } else { -1.0 },
                });
            }
        }

        hits
    }

    fn register_contact(&mut self, hit: &PendingHit, blocked: bool) {
        let i = hit.attacker_idx;
        if !blocked { self.character_contact(i, hit.source_move, hit.source_cast); }
        let f = &mut self.fighters[i];
        if f.state == FighterStateKind::Attack && f.current_move_idx == Some(hit.source_move)
            && f.cast_id == hit.source_cast {
            if blocked { f.move_was_blocked = true; } else { f.move_has_hit = true; }
            if !hit.is_projectile {
                f.melee_contact = true;
                f.cast_hits_dealt += 1;
                f.last_hit_frame = f.state_frame;
            }
        }
    }

    fn apply_hits(&mut self, hits: Vec<PendingHit>, events: &mut Vec<String>) {
        // Snapshot pre-resolution state so simultaneous P1/P2 hit trades are strictly order-independent
        let pre_facing = [self.fighters[0].facing, self.fighters[1].facing];
        let pre_guard = self.fighters.each_ref().map(|f| f.state == FighterStateKind::Blockstun ||
            (f.state == FighterStateKind::Guard && f.on_ground && f.state_frame >= self.rules.guard_startup_frames));
        let pre_x = [self.fighters[0].x, self.fighters[1].x];
        let pre_counter = [
            self.fighters[0].in_counter_window(&self.fighter_cfgs[0]),
            self.fighters[1].in_counter_window(&self.fighter_cfgs[1]),
        ];
        let pre_counter_followup = [
            self.fighters[0]
                .current_move_idx
                .and_then(|m| self.fighter_cfgs[0].moves[m].counter_followup_idx),
            self.fighters[1]
                .current_move_idx
                .and_then(|m| self.fighter_cfgs[1].moves[m].counter_followup_idx),
        ];
        let pre_armor = [
            self.fighters[0].in_super_armor(&self.fighter_cfgs[0]),
            self.fighters[1].in_super_armor(&self.fighter_cfgs[1]),
        ];
        let pre_super_steel = [
            self.fighters[0].in_super_steel(&self.fighter_cfgs[0]),
            self.fighters[1].in_super_steel(&self.fighter_cfgs[1]),
        ];

        let throw_contact = [0, 1].map(|i| hits.iter().any(|h| h.target_idx == i && h.is_throw));
        // Resolve both deferred super costs before capping any same-frame gains.
        // Otherwise a full-meter defender can lose the gain purely by seat order.
        let mut earned_qi = [0.0_f32; 2];
        let mut counter_consumed = [false; 2];
        let mut guard_broken_now = [false; 2];
        for hit in hits {
            let def = hit.target_idx;
            let atk = hit.attacker_idx;

            // Update/retire projectile on contact (3.7 Bullet hitTimes + hitSpeed)
            if let Some(pid) = hit.projectile_id {
                if let Some(p) = self.projectiles.iter_mut().find(|p| p.id == pid) {
                    p.hits_landed += 1;
                    p.last_hit_frame = self.frame;
                    if let Some(hvx) = p.hit_vx {
                        let sign = if p.vx >= 0.0 { 1.0 } else { -1.0 };
                        p.vx = hvx.abs() * sign;
                    }
                    if let Some(hvy) = p.hit_vy {
                        p.vy = hvy;
                    }
                    if p.max_hits > 0 && p.hits_landed >= p.max_hits {
                        if p.piercing {
                            p.has_hit_target = true;
                        } else {
                            p.alive = false;
                        }
                    }
                }
            }

            if !self.fighters[def].can_receive_hit() || counter_consumed[def] || guard_broken_now[def]
                || (throw_contact[def] && !hit.is_throw) { continue; }

            // 0. 3.7 Corner reverse pushback (FighterMcHurtCtrl.as:262-280)
            if !hit.is_projectile && !hit.is_throw && !hit.is_intermediate_multihit {
                let def_margin = self.fighter_cfgs[def].config.body_width * 0.5 + 4.0;
                let near_wall = pre_x[def] <= def_margin + 10.0
                    || pre_x[def] >= self.map.width - def_margin - 10.0;
                if near_wall && (pre_x[def] - pre_x[atk]).abs() < self.rules.corner_pushback_dist {
                    let push = (-hit.knockback_x * hit.attacker_facing * self.rules.corner_pushback_scale)
                        .clamp(-14.0, 14.0);
                    self.fighters[atk].vx = push * 0.55;
                }
            }

            // 1. Check Counter Stance (e.g., Sasuke Chidori Nagashi SU!)
            if !hit.is_throw && pre_counter[def] {
                if let Some(f_idx) = pre_counter_followup[def] {
                    counter_consumed[def] = true;
                    self.fighters[def].counters_triggered += 1;
                    if self.fighter_cfgs[def].config.id == "sasuke" {
                        self.fighters[def].stamina = self.rules.max_stamina;
                        self.fighters[def].stamina_overload = false;
                        self.fighters[def].stamina_delay = 0;
                    }
                    let dx = pre_x[atk] - pre_x[def];
                    self.fighters[def].facing = if dx.abs() < 1e-4 {
                        -pre_facing[atk]
                    } else if dx > 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    self.enter_move(def, f_idx);
                    self.fighters[def].invuln_frames = 12;
                    events.push(format!("p{}_counter_trigger", def + 1));
                    continue;
                }
            }

            // 2. Check Guard (3.7 FighterMcHurtCtrl.as:723-843 + 3.8.8.3 anti_guard)
            let is_guarding = pre_guard[def];
            let from_front = if hit.is_projectile {
                (hit.source_vx * pre_facing[def]) < 0.0
            } else {
                ((hit.source_x - pre_x[def]) * pre_facing[def]) >= -6.0
            };

            if is_guarding && !hit.is_throw && !hit.strong_guard_break && from_front {
                // Compute guard stamina cost: breaks_guard drains 90% max stamina (3.7),
                // anti_guard doubles normal drain (3.8.8.3 L30).
                let mut def_energy = if hit.breaks_guard {
                    self.rules.max_stamina * self.rules.guard_break_stamina_rate
                } else if hit.guard_damage > 0.0 {
                    hit.guard_damage
                } else {
                    (hit.damage * self.rules.guard_energy_damage_rate)
                        .min(self.rules.guard_energy_damage_cap)
                };
                if !hit.breaks_guard && hit.anti_guard {
                    def_energy *= 2.0;
                }

                // Real 3.8.8.6 measured: exact zero (e.g. 50 - 50 == 0 on Ichigo S+I) holds guard with 5% chip;
                // strictly insufficient stamina (e.g. 44 < 50 on Uryuu S+I) triggers GuardBreak (10% dmg + overload).
                let broken = self.fighters[def].stamina < def_energy;
                self.spend_stamina(def, def_energy);
                self.fighters[def].blocks_performed += 1;
                // Real 3.8.8.6 measured: blocked contact uses the same qi formulas as clean hit
                // (attacker melee 0.17 / bullet 0.10, defender 0.08, all capped at 20.0 per hit).
                if !hit.is_bisha_or_super && self.fighters[def].ghost_chain_count == 0 {
                    let atk_rate = if hit.is_projectile {
                        self.rules.qi_gain_projectile_rate
                    } else {
                        self.rules.qi_gain_melee_rate
                    };
                    let atk_qi = (hit.damage * atk_rate).min(self.rules.qi_gain_hit_cap);
                    earned_qi[atk] += atk_qi;
                }
                let def_qi = (hit.damage * self.rules.qi_gain_defender_rate).min(self.rules.qi_gain_hit_cap);
                earned_qi[def] += def_qi;
                self.register_contact(&hit, true);
                self.fighters[def].blocked_by_cast = Some(hit.source_cast);
                self.fighters[def].be_hit_gap = hit.hit_gap_override.unwrap_or(self.rules.defense_gap_frames);

                if broken {
                    // 3.7 doBreakDefense: 10% guard break damage + full break stun
                    let break_dmg = hit.damage * self.rules.guard_break_damage_rate;
                    if break_dmg > 0.0 {
                        let applied = break_dmg.min(self.fighters[def].hp);
                        self.fighters[def].hp = (self.fighters[def].hp - applied).max(0.0);
                        self.fighters[atk].total_damage_dealt += applied;
                    }
                    guard_broken_now[def] = true;
                    self.fighters[def].state = FighterStateKind::GuardBreak;
                    self.fighters[def].state_frame = 0;
                    self.fighters[def].stun_remaining = self.rules.guard_break_stun_frames;
                    self.fighters[def].stamina_overload = true;
                    self.fighters[def].vx = hit.attacker_facing * (hit.knockback_x.clamp(5.0, 10.0) * 0.7);
                    self.fighters[atk].guard_breaks_inflicted += 1;
                    events.push(format!("p{}_guard_break", def + 1));
                } else {
                    // 3.7 Guard chip damage (default 5% on held guard; lethal if configured)
                    let chip_raw = hit.damage * self.rules.guard_chip_rate;
                    if chip_raw > 0.0 {
                        if self.rules.guard_chip_lethal {
                            let applied = chip_raw.min(self.fighters[def].hp);
                            self.fighters[def].hp = (self.fighters[def].hp - applied).max(0.0);
                            self.fighters[atk].total_damage_dealt += applied;
                        } else if self.fighters[def].hp > 1.0 {
                            let applied = chip_raw.min(self.fighters[def].hp - 1.0);
                            self.fighters[def].hp -= applied;
                            self.fighters[atk].total_damage_dealt += applied;
                        }
                    }
                    self.fighters[def].state = FighterStateKind::Blockstun;
                    self.fighters[def].state_frame = 0;
                    self.fighters[def].stun_remaining = hit.blockstun;
                    self.fighters[def].vx = hit.attacker_facing * (hit.knockback_x * 0.55);
                    events.push(format!("p{}_block", def + 1));
                }
                continue;
            }

            // Back-hit while guarding logs explicit event
            if is_guarding && !from_front && !hit.is_throw {
                events.push(format!("p{}_crossup_hit", atk + 1));
            }

            // 3. Two-tier Steel Body / Super Armor (3.7 FighterMcHurtCtrl.as:430-495)
            if pre_super_steel[def] && self.fighters[def].hp > 0.0 {
                let dmg = (hit.damage * self.rules.super_steel_armor_damage_rate).min(self.fighters[def].hp);
                self.fighters[def].hp = (self.fighters[def].hp - dmg).max(0.0);
                self.fighters[atk].total_damage_dealt += dmg;
                self.spend_stamina(def, hit.damage * 0.20);
                self.fighters[def].be_hit_gap = hit.hit_gap_override.unwrap_or(self.rules.hurt_gap_frames);
                self.register_contact(&hit, false);
                events.push(format!("p{}_super_armor_absorb", def + 1));
                continue;
            }
            if !hit.is_throw
                && !hit.is_bisha_or_super
                && pre_armor[def]
                && !self.fighters[def].stamina_overload
            {
                let dmg = (hit.damage * self.rules.steel_armor_damage_rate).min(self.fighters[def].hp);
                self.fighters[def].hp = (self.fighters[def].hp - dmg).max(0.0);
                self.fighters[atk].total_damage_dealt += dmg;
                let stam = if hit.breaks_guard { hit.damage } else { hit.damage * 0.40 };
                self.spend_stamina(def, stam);
                self.fighters[def].be_hit_gap = hit.hit_gap_override.unwrap_or(self.rules.hurt_gap_frames);
                self.register_contact(&hit, false);
                events.push(format!("p{}_armor_absorb", def + 1));
                continue;
            }

            // 4. Clean Hit with Infinite Combo Protection, Juggle Inheritance & Scaling
            let was_in_combo = matches!(
                self.fighters[def].state,
                FighterStateKind::Hitstun | FighterStateKind::GuardBreak
            ) || (self.fighters[def].state == FighterStateKind::Knockdown
                && !self.fighters[def].knockdown_protected
                && self.fighters[def].knockdown_phase == KnockdownPhase::AirFly);
            if !was_in_combo { self.clear_chain(def); }
            let move_name = self.fighter_cfgs[atk].moves[hit.source_move].spec.id.as_str();
            // "Repeated skill" is a new cast, not a second pellet, hitbox tick, or a normal J string.
            let special = !(move_name.starts_with("attack_") || move_name == "air_attack" || move_name == "z_attack_4" || hit.is_throw);
            let repeated = special && self.fighters[def].skill_casts_taken.iter().any(|&(m,c)| m == hit.source_move && c != hit.source_cast);
            if self.rules.infinite_combo_protection && repeated {
                // This is protective knockdown, not a fresh hit confirm, super payment or
                // meter event. Consume the actual hitbox without opening a cancel window.
                if !hit.is_projectile && self.fighters[atk].cast_id == hit.source_cast {
                    let f = &mut self.fighters[atk];
                    f.melee_contact = true;
                    f.cast_hits_dealt += 1;
                    f.last_hit_frame = f.state_frame;
                }
                self.protected_knockdown(def);
                events.push(format!("p{}_repeated_skill_knockdown", def + 1));
                continue;
            }
            if special && !self.fighters[def].skill_casts_taken.contains(&(hit.source_move, hit.source_cast)) {
                self.fighters[def].skill_casts_taken.push((hit.source_move, hit.source_cast));
            }
            self.register_contact(&hit, false);
            let combo_count = if was_in_combo {
                self.fighters[def].combo_hits_taken + 1
            } else {
                1
            };

            let dmg_scale = if self.rules.infinite_combo_protection && !hit.is_bisha_or_super {
                (1.0 - self.rules.combo_damage_decay_per_hit * ((combo_count - 1) as f32))
                    .max(self.rules.combo_min_damage_scale)
            } else {
                1.0
            };
            let stun_scale = if self.rules.infinite_combo_protection {
                (1.0 - self.rules.combo_stun_decay_per_hit * ((combo_count - 1) as f32))
                    .max(self.rules.combo_min_stun_scale)
            } else {
                1.0
            };

            let ghosts = self.fighters[def].ghost_chain_count;
            let ghost_scale = if ghosts == 0 { 1.0 } else { self.rules.ghost_chain_damage_scales[(ghosts as usize - 1).min(2)].clamp(0.0, 1.0) };
            let final_dmg = hit.damage * dmg_scale * ghost_scale;
            let final_hitstun = if hit.is_throw { hit.hitstun } else {
                ((hit.hitstun as f32) * stun_scale).round().max(8.0) as u32
            };

            let applied_damage = final_dmg.min(self.fighters[def].hp);
            self.fighters[def].hp = (self.fighters[def].hp - final_dmg).max(0.0);
            self.fighters[atk].total_damage_dealt += applied_damage;
            self.fighters[atk].hits_landed += 1;
            self.fighters[atk].current_combo_dealt = combo_count;
            if combo_count > self.fighters[atk].max_combo_dealt {
                self.fighters[atk].max_combo_dealt = combo_count;
            }

            // Qi gain (real 3.8.8.6 measured: attacker melee 0.17 / bullet 0.10, defender 0.08, capped at 20.0 per hit)
            if !hit.is_bisha_or_super && ghosts == 0 {
                let atk_rate = if hit.is_projectile {
                    self.rules.qi_gain_projectile_rate
                } else {
                    self.rules.qi_gain_melee_rate
                };
                let spec = &self.fighter_cfgs[atk].moves[hit.source_move].spec;
                let atk_qi = if hit.is_throw && hit.damage == 0.0 {
                    spec.throw_grab_qi
                } else if hit.is_throw && hit.damage >= 150.0 {
                    15.0
                } else {
                    (final_dmg * atk_rate).min(self.rules.qi_gain_hit_cap)
                };
                earned_qi[atk] += atk_qi;
            }
            let def_qi = (final_dmg * self.rules.qi_gain_defender_rate).min(self.rules.qi_gain_hit_cap);
            earned_qi[def] += def_qi;

            self.fighters[def].combo_hits_taken = combo_count;
            self.fighters[def].combo_damage_taken += final_dmg;
            self.fighters[def].last_hit_damage = applied_damage;
            self.fighters[def].combo_stun_meter += final_hitstun as f32;
            self.fighters[def].current_move_idx = None;
            self.fighters[def].move_has_hit = false;
            self.fighters[def].move_was_blocked = false;
            self.fighters[def].hit_no_escape = hit.no_escape || hit.breaks_guard || hit.is_bisha_or_super;
            self.fighters[def].combo_escape_locked |= hit.is_throw || hit.strong_guard_break;
            self.fighters[def].ghost_landing_lag = false;
            self.fighters[def].be_hit_gap = hit.hit_gap_override.unwrap_or(self.rules.hurt_gap_frames);

            // Gentle suction on intermediate multi-hit melee so all hits land reliably
            if hit.is_intermediate_multihit && !hit.is_projectile && hit.hit_pull_x > 0.0 {
                let dx_pull = hit.hitbox_center_x - self.fighters[def].x;
                let step_x = dx_pull.clamp(-hit.hit_pull_x, hit.hit_pull_x);
                let margin = self.fighter_cfgs[def].config.body_width * 0.5 + 4.0;
                self.fighters[def].x = (self.fighters[def].x + step_x).clamp(margin, self.map.width - margin);
            }

            let hit_limit_triggered = self.rules.infinite_combo_protection
                && !hit.is_bisha_or_super
                && (combo_count >= self.rules.combo_max_hits
                    || self.fighters[def].combo_stun_meter >= self.rules.combo_max_stun_meter);

            let kb_dir = hit.attacker_facing;
            let was_on_ground = self.fighters[def].on_ground;

            if hit_limit_triggered {
                self.fighters[def].state = FighterStateKind::Knockdown;
                self.fighters[def].knockdown_phase = KnockdownPhase::AirFly;
                self.fighters[def].knockdown_protected = true;
                self.fighters[def].state_frame = 0;
                self.fighters[def].stun_remaining = 0;
                self.fighters[def].vx = kb_dir * hit.knockback_x.max(10.0);
                self.fighters[def].vy = hit.knockback_y.max(8.5);
                self.fighters[def].on_ground = false;
                self.fighters[def].hurt_fly_min_frames = self.rules.hurt_fly_min_frames;
                self.fighters[def].hurt_y_max = self.fighters[def].y;
                self.fighters[def].is_heavy_down = false;
                self.fighters[def].fast_wakeup_window = 0;
                self.fighters[def].invuln_frames = 22;
                events.push(format!("p{}_combo_limit_protection", def + 1));
            } else {
                match hit.hurt_type {
                    HurtType::DirectDown => {
                        // 3.8.8 L83: immediate unjuggleable knockdown (e.g. throw / bisha finisher)
                        self.fighters[def].state = FighterStateKind::Knockdown;
                        self.fighters[def].knockdown_phase = KnockdownPhase::Lie;
                        self.fighters[def].knockdown_protected = false;
                        self.fighters[def].is_heavy_down = false;
                        self.fighters[def].state_frame = 0;
                        self.fighters[def].stun_remaining = 0;
                        self.fighters[def].vx = kb_dir * hit.knockback_x.max(9.0);
                        self.fighters[def].vy = hit.knockback_y.max(6.0);
                        self.fighters[def].on_ground = false;
                        self.fighters[def].lie_frames_remaining = if hit.direct_down_frames > 0 {
                            hit.direct_down_frames
                        } else {
                            self.rules.knockdown_frames
                        };
                        self.fighters[def].fast_wakeup_window = self.rules.fast_wakeup_window_frames;
                        events.push(format!("p{}_knockdown", def + 1));
                    }
                    HurtType::Launch => {
                        // 3.7 FighterMC.playHurtFly: airborne launch (juggleable after be_hit_gap, bounces on floor!)
                        let heavy = hit.knockback_y < self.rules.heavy_down_vy_threshold;
                        let launch_vy = if heavy {
                            hit.knockback_y
                        } else if was_on_ground {
                            hit.knockback_y.max(7.5) + self.rules.hurt_y_add_ground * 0.5
                        } else {
                            hit.knockback_y.max(7.5) + self.rules.hurt_y_add_air * 0.35
                        };
                        self.fighters[def].state = FighterStateKind::Knockdown;
                        self.fighters[def].knockdown_phase = KnockdownPhase::AirFly;
                        self.fighters[def].knockdown_protected = false;
                        self.fighters[def].is_heavy_down = heavy;
                        self.fighters[def].state_frame = 0;
                        self.fighters[def].stun_remaining = 0;
                        self.fighters[def].vx = kb_dir * hit.knockback_x.max(7.0);
                        self.fighters[def].vy = launch_vy;
                        self.fighters[def].on_ground = false;
                        self.fighters[def].hurt_fly_min_frames = if was_on_ground && !heavy {
                            self.rules.hurt_fly_min_frames
                        } else {
                            0
                        };
                        self.fighters[def].hurt_y_max = self.fighters[def].y;
                        self.fighters[def].fast_wakeup_window = 0;
                        events.push(format!("p{}_knockdown", def + 1));
                    }
                    HurtType::Normal => {
                        // 3.7 hurtType=0: standing/air Hitstun with air-juggle lift (HURT_Y_ADD_INAIR)
                        self.fighters[def].state = FighterStateKind::Hitstun;
                        self.fighters[def].knockdown_phase = KnockdownPhase::None;
                        self.fighters[def].state_frame = 0;
                        self.fighters[def].stun_remaining = final_hitstun;
                        self.fighters[def].vx = kb_dir * hit.knockback_x;
                        if !was_on_ground && hit.knockback_y <= 0.5 {
                            self.fighters[def].vy = self.fighters[def].vy.max(self.rules.hurt_y_add_air);
                        } else if hit.knockback_y > 0.5 {
                            let lift = if was_on_ground {
                                hit.knockback_y + self.rules.hurt_y_add_ground * 0.35
                            } else {
                                hit.knockback_y.max(self.rules.hurt_y_add_air)
                            };
                            self.fighters[def].vy = lift;
                            self.fighters[def].on_ground = false;
                        }
                        events.push(format!("p{}_hit", def + 1));
                    }
                }
            }
        }

        for (fighter, gain) in self.fighters.iter_mut().zip(earned_qi) {
            fighter.qi = (fighter.qi + gain).min(self.rules.max_qi);
        }

        // Normalize interrupted fighters identically after simultaneous trades
        for i in 0..2 {
            if self.fighters[i].state != FighterStateKind::Attack {
                self.fighters[i].current_move_idx = None;
                self.fighters[i].move_has_hit = false;
                self.fighters[i].move_was_blocked = false;
            }
        }
        self.projectiles.retain(|p| p.alive);
    }

    fn update_stamina_regen(&mut self, i: usize) {
        let f = &mut self.fighters[i];
        // Ground impact ends the previous expenditure delay. Fast rise
        // spends stamina again and starts its own delay.
        if f.state == FighterStateKind::Knockdown && f.on_ground {
            f.stamina_delay = 0;
        }
        if f.stamina_delay > 0 {
            f.stamina_delay -= 1;
            return;
        }
        if !f.on_ground { return; }
        let scale = match f.state {
            FighterStateKind::Guard | FighterStateKind::Blockstun => 0.4,
            FighterStateKind::Attack => 0.55,
            FighterStateKind::Idle | FighterStateKind::Walk | FighterStateKind::Hitstun
            | FighterStateKind::GuardBreak | FighterStateKind::Knockdown
            | FighterStateKind::Wakeup => 1.0,
            _ => return,
        };
        let rate = if f.stamina_overload {
            self.rules.stamina_regen_overload
        } else {
            self.rules.stamina_regen_normal * scale
        };
        f.stamina = (f.stamina + rate).min(self.rules.max_stamina);
        if f.stamina >= self.rules.stamina_overload_threshold {
            f.stamina_overload = false;
        }
    }

    pub fn stats(&self) -> MatchStats {
        MatchStats {
            winner: self.winner,
            total_frames: self.frame,
            finish_reason: self.finish_reason.clone(),
            p1_hp: self.fighters[0].hp,
            p2_hp: self.fighters[1].hp,
            p1_qi: self.fighters[0].qi,
            p2_qi: self.fighters[1].qi,
            p1_damage_dealt: self.fighters[0].total_damage_dealt,
            p2_damage_dealt: self.fighters[1].total_damage_dealt,
            p1_hits_landed: self.fighters[0].hits_landed,
            p2_hits_landed: self.fighters[1].hits_landed,
            p1_max_combo: self.fighters[0].max_combo_dealt,
            p2_max_combo: self.fighters[1].max_combo_dealt,
            p1_blocks: self.fighters[0].blocks_performed,
            p2_blocks: self.fighters[1].blocks_performed,
            p1_ghost_steps: self.fighters[0].ghost_steps_used,
            p2_ghost_steps: self.fighters[1].ghost_steps_used,
            p1_escapes: self.fighters[0].escapes_used,
            p2_escapes: self.fighters[1].escapes_used,
            p1_counters: self.fighters[0].counters_triggered,
            p2_counters: self.fighters[1].counters_triggered,
            p1_guard_breaks: self.fighters[0].guard_breaks_inflicted,
            p2_guard_breaks: self.fighters[1].guard_breaks_inflicted,
        }
    }

    pub fn current_snapshot_json(&self) -> Result<String, String> {
        let snap = self
            .delay_buffer
            .back()
            .ok_or_else(|| "Empty frame buffer".to_string())?;
        serde_json::to_string(snap).map_err(|e| format!("Snapshot serialization failed: {}", e))
    }

    pub fn map_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.map).map_err(|e| format!("Map serialization failed: {}", e))
    }

    pub fn export_replay_json(&self, p1_bot_name: &str, p2_bot_name: &str) -> Result<String, String> {
        #[derive(Serialize)]
        struct ReplayPayload<'a> {
            format_version: &'static str,
            ruleset_id: &'a str,
            fps: u32,
            round_time_frames: u32,
            obs_delay_frames: usize,
            seed: u64,
            map: &'a MapConfig,
            p1: FighterMeta<'a>,
            p2: FighterMeta<'a>,
            stats: MatchStats,
            frames: &'a [FrameSnapshot],
            actions: &'a [[u8; 2]],
            mirror_p2: bool,
        }
        #[derive(Serialize)]
        struct FighterMeta<'a> {
            fighter_id: &'a str,
            name: &'a str,
            faction: Faction,
            color: &'a str,
            accent_color: &'a str,
            max_hp: f32,
            bot_name: &'a str,
        }
        let payload = ReplayPayload {
            format_version: "bvn_replay_v1",
            ruleset_id: &self.rules.ruleset_id,
            fps: self.rules.fps,
            round_time_frames: self.rules.round_time_frames,
            obs_delay_frames: self.rules.obs_delay_frames,
            seed: self.seed,
            map: &self.map,
            p1: FighterMeta {
                fighter_id: &self.fighter_cfgs[0].config.id,
                name: &self.fighter_cfgs[0].config.name,
                faction: self.fighter_cfgs[0].config.faction,
                color: &self.fighter_cfgs[0].config.color,
                accent_color: &self.fighter_cfgs[0].config.accent_color,
                max_hp: self.fighters[0].max_hp,
                bot_name: p1_bot_name,
            },
            p2: FighterMeta {
                fighter_id: &self.fighter_cfgs[1].config.id,
                name: &self.fighter_cfgs[1].config.name,
                faction: self.fighter_cfgs[1].config.faction,
                color: &self.fighter_cfgs[1].config.color,
                accent_color: &self.fighter_cfgs[1].config.accent_color,
                max_hp: self.fighters[1].max_hp,
                bot_name: p2_bot_name,
            },
            stats: self.stats(),
            frames: &self.replay_frames,
            actions: &self.replay_actions,
            mirror_p2: self.mirror_p2,
        };
        serde_json::to_string(&payload).map_err(|e| format!("Replay serialization failed: {}", e))
    }
}
