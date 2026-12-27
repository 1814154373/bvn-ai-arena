#[cfg(test)]
mod boundaries;
#[cfg(test)]
mod source_parity;
mod characters;

use crate::config::{CompiledFighter, Faction, GameDataBundle, MapConfig, RulesConfig};
use crate::state::{
    build_observation, Action, FighterRuntime, FighterSnapshot, FighterStateKind, FrameSnapshot,
    ProjectileRuntime, ProjectileSnapshot, NUM_ACTIONS, OBS_DIM,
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
    qi_gain_hit: f32,
    qi_gain_block: f32,
    breaks_guard: bool,
    strong_guard_break: bool,
    is_throw: bool,
    is_knockdown: bool,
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
        self.seed = seed;
        let (spawn_p1, spawn_p2) = symmetric_spawn_positions(&self.map, &self.rules, seed);
        self.fighters[0] =
            FighterRuntime::new(&self.fighter_cfgs[0], &self.rules, spawn_p1, 1.0);
        self.fighters[1] =
            FighterRuntime::new(&self.fighter_cfgs[1], &self.rules, spawn_p2, -1.0);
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
                mask[Action::Dash as usize] = f.ghost_dash_window > 1 && f.stamina >= self.rules.dash_stamina_cost;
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
                mask[Action::Dash as usize] = f.stamina >= self.rules.dash_stamina_cost;
            }
            FighterStateKind::GuardBreak
            | FighterStateKind::Wakeup
            | FighterStateKind::ReiatsuBurst => {}
            FighterStateKind::Knockdown => {
                if f.on_ground
                    && !f.knockdown_protected
                    && next_sf >= 10
                    && f.stamina >= self.rules.fast_wakeup_stamina_cost
                {
                    mask[Action::Dash as usize] = true;
                }
            }
            FighterStateKind::Substitution => {
                mask[Action::MoveLeft as usize] = true;
                mask[Action::MoveRight as usize] = true;
                if next_sf >= self.rules.substitution_dash_cancel_start
                    && f.stamina >= self.rules.dash_stamina_cost
                {
                    mask[Action::Dash as usize] = true;
                }
                if next_sf >= self.rules.substitution_special_frames && f.on_ground {
                    mask[Action::Guard as usize] = true;
                }
            }
            FighterStateKind::Dash => {
                if next_sf >= 4 {
                    for a_idx in 7..=16 {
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
                        for a_idx in 7..=16 {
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
                if next_sf >= 2 {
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
        if f.stamina >= self.rules.dash_stamina_cost {
            mask[Action::Dash as usize] = true;
        }
        for a_idx in 7..=16 {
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

        // 1. Tick per-frame cooldowns & invuln
        for i in 0..2 {
            self.fighters[i].last_action = actions[i] as u8;
            self.fighters[i].ghost_dash_window = self.fighters[i].ghost_dash_window.saturating_sub(1);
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
        let mut burst_triggers: [bool; 2] = [false, false];
        for i in 0..2 {
            if actions[i] == Action::Escape && self.fighters[i].can_escape(&self.rules) {
                self.trigger_escape(i, &mut burst_triggers, &mut events);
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
                    let dmg = self.rules.reiatsu_burst_damage;
                    self.fighters[opp].hp = (self.fighters[opp].hp - dmg).max(0.0);
                    self.fighters[i].total_damage_dealt += dmg;
                    self.fighters[opp].vx = dir * 13.5;
                    self.fighters[opp].vy = 7.5;
                    self.fighters[opp].on_ground = false;
                    self.fighters[opp].state = FighterStateKind::Hitstun;
                    self.fighters[opp].state_frame = 0;
                    self.fighters[opp].stun_remaining = 20;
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

        // 6. Physics integration (gravity, platform landing, walls)
        let before_physics = [self.fighters[0].x, self.fighters[1].x];
        for i in 0..2 {
            self.integrate_physics(i);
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

        // 8. Projectile movement, clashes & sword deflection
        self.update_projectiles_and_deflects(&mut events);

        // 9. Simultaneous Hit Detection (Melee + Projectiles)
        let pending_hits = self.collect_hits();
        self.apply_hits(pending_hits, &mut events);
        if !self.rules.training_mode {
            for i in 0..2 {
                let f = &self.fighters[i];
                if f.state == FighterStateKind::Hitstun && f.combo_hits_taken > 0 && f.stun_remaining == 0 {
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
        f.stamina_overload |= cost > f.stamina;
        f.stamina = (f.stamina - cost).max(0.0);
        f.stamina_delay = self.rules.fps * 4 / 5;
    }

    fn trigger_escape(&mut self, i: usize, burst_triggers: &mut [bool; 2], events: &mut Vec<String>) {
        let opp = 1 - i;
        let faction = self.fighter_cfgs[i].config.faction;
        self.spend_stamina(i, self.rules.escape_stamina_cost);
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
                self.fighters[i].vx = 0.0;
                self.fighters[i].vy = 0.0;
                burst_triggers[i] = true;
                events.push(format!("p{}_reiatsu_burst", i + 1));
            }
            Faction::Naruto => {
                // Teleport behind opponent, clamped within stage walls
                let opp_x = self.fighters[opp].x;
                let opp_y = self.fighters[opp].y;
                let opp_face = self.fighters[opp].facing;
                let desired_x = opp_x - opp_face * self.rules.substitution_behind_dist;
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
                // Partial stamina refund on clean substitution escape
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
        f.ghost_chain_count = 0;
        f.skill_casts_taken.clear();
        f.combo_escape_locked = false;
        f.hit_no_escape = false;
        f.knockdown_protected = false;
        self.fighters[1 - def].current_combo_dealt = 0;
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
    }

    fn trigger_ghost_step(&mut self, i: usize, direction: Action, opp_x: f32, events: &mut Vec<String>) -> f32 {
        let opp = 1 - i;
        let self_x = self.fighters[i].x;
        let margin = self.fighter_cfgs[i].config.body_width * 0.5 + 8.0;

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
        let new_x = if rising || falling { self_x } else {
            (self_x + dir * self.rules.ghost_step_distance).clamp(margin, self.map.width - margin)
        };
        self.fighters[i].x = new_x;
        // The configured blink distance is the entire horizontal activation-frame delta.
        self.fighters[i].vx = 0.0;
        if rising {
            self.fighters[i].on_ground = false;
            self.fighters[i].vy = self.fighter_cfgs[i].config.jump_velocity;
            self.fighters[i].ghost_landing_lag = true;
            events.push(format!("p{}_ghost_rise", i + 1));
        } else if falling {
            self.fighters[i].vy = self.rules.max_fall_speed;
            self.fighters[i].ghost_landing_lag = true;
            events.push(format!("p{}_ghost_dive", i + 1));
        } else {
            events.push(format!("p{}_ghost_ground_lunge", i + 1));
        }
        // Cancel rewards belong to an active, connected cast; a free move from
        // neutral must not consume a stale hit/guard flag from a finished attack.
        let cancelling = self.fighters[i].state == FighterStateKind::Attack;
        if cancelling && self.fighters[i].move_has_hit
            && self.fighters[opp].state == FighterStateKind::Hitstun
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
                    if state == FighterStateKind::Hitstun && self.fighters[i].combo_hits_taken > 0
                        && !self.rules.training_mode {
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
                        } else if act == Action::Dash && self.fighters[i].stamina >= self.rules.dash_stamina_cost {
                            self.start_dash(i, self.fighters[i].facing);
                        }
                    }
                }
                return;
            }
            FighterStateKind::Knockdown => {
                // Fast wake-up with Dash (快起) after 10 frames on ground
                if self.fighters[i].on_ground
                    && !self.fighters[i].knockdown_protected
                    && self.fighters[i].state_frame >= 10
                    && act == Action::Dash
                    && self.fighters[i].stamina >= self.rules.fast_wakeup_stamina_cost
                {
                    self.spend_stamina(i, self.rules.fast_wakeup_stamina_cost);
                    self.fighters[i].state = FighterStateKind::Wakeup;
                    self.fighters[i].state_frame = 0;
                    self.fighters[i].invuln_frames = self.rules.wakeup_invuln_frames;
                    self.clear_chain(i);
                    events.push(format!("p{}_fast_wakeup", i + 1));
                    return;
                }
                if self.fighters[i].on_ground && self.fighters[i].state_frame >= self.rules.knockdown_frames {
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
                    && self.fighters[i].stamina >= self.rules.dash_stamina_cost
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
                // Immediately actionable on frame >= 2, auto-exits at frame 5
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
                let dash_frames = self.fighter_cfgs[i].config.dash_frames;
                let dash_speed = self.fighter_cfgs[i].config.dash_speed;
                self.fighters[i].vx = self.fighters[i].dash_dir * dash_speed;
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
                && self.fighters[i].stamina >= self.rules.dash_stamina_cost => {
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
                if self.fighters[i].stamina >= self.rules.dash_stamina_cost {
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
        self.fighters[i].vx = dir * self.fighter_cfgs[i].config.dash_speed;
        if !self.fighters[i].on_ground {
            self.fighters[i].vy = self.fighters[i].vy.max(0.0);
        }
        self.fighters[i].state = FighterStateKind::Dash;
        self.fighters[i].state_frame = 0;
        self.fighters[i].invuln_frames = self
            .fighters[i]
            .invuln_frames
            .max(self.fighter_cfgs[i].config.dash_invuln_frames);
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
        let (qi_cost, stam_cost, inv_s, inv_e) = {
            let spec = &self.fighter_cfgs[i].moves[move_idx].spec;
            (
                spec.qi_cost,
                spec.stamina_cost,
                spec.invuln_frames[0],
                spec.invuln_frames[1],
            )
        };
        self.fighters[i].cast_id += 1;
        self.fighters[i].melee_contact = false;
        let qi_cost = self.character_cast_cost(i, move_idx, qi_cost);
        if qi_cost > 0.0 {
            self.fighters[i].qi = (self.fighters[i].qi - qi_cost).max(0.0);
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
                breaks_guard: ps.breaks_guard || ps.strong_guard_break,
                strong_guard_break: ps.strong_guard_break,
                is_knockdown: ps.is_knockdown,
                no_escape: ps.no_escape,
                is_super: ps.is_super,
                piercing: ps.piercing,
                has_hit_target: false,
                color: ps.color,
                alive: true,
            });
        }
    }

    fn integrate_physics(&mut self, i: usize) {
        let prev_y = self.fighters[i].y;
        let margin = self.fighter_cfgs[i].config.body_width * 0.5 + 4.0;

        // Horizontal friction during hitstun / blockstun / knockdown
        match self.fighters[i].state {
            FighterStateKind::Hitstun
            | FighterStateKind::Blockstun
            | FighterStateKind::GuardBreak
            | FighterStateKind::Knockdown => {
                if self.fighters[i].on_ground {
                    self.fighters[i].vx *= 0.80;
                } else {
                    self.fighters[i].vx *= 0.96;
                }
            }
            _ => {}
        }

        // Apply gravity when airborne (except during dash / reiatsu burst)
        if !self.fighters[i].on_ground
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

        // Check one-way platform landing
        let mut landed = false;
        let mut land_y = self.map.floor_y;

        if self.fighters[i].vy <= 0.0 && self.fighters[i].drop_through_timer == 0 {
            for plat in &self.map.platforms {
                if new_x >= plat.x_min
                    && new_x <= plat.x_max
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
            self.fighters[i].y = land_y;
            self.fighters[i].vy = 0.0;
            if !self.fighters[i].on_ground {
                self.fighters[i].on_ground = true;
                self.fighters[i].jumps_left = FighterRuntime::FULL_JUMPS;
                let ghost_landing = self.fighters[i].ghost_landing_lag;
                self.fighters[i].ghost_landing_lag = false;
                // Cancel air-only moves upon landing
                if self.fighters[i].state == FighterStateKind::Attack {
                    if let Some(m_idx) = self.fighters[i].current_move_idx {
                        if self.fighter_cfgs[i].moves[m_idx].spec.air_only {
                            self.fighters[i].current_move_idx = None;
                            self.fighters[i].state = FighterStateKind::Idle;
                            self.fighters[i].state_frame = 0;
                        }
                    }
                } else if self.fighters[i].state == FighterStateKind::Jump {
                    self.fighters[i].state = FighterStateKind::Idle;
                    self.fighters[i].state_frame = 0;
                }
                if ghost_landing && matches!(self.fighters[i].state, FighterStateKind::Idle | FighterStateKind::Jump | FighterStateKind::GhostStep) {
                    self.fighters[i].state = FighterStateKind::GhostStep;
                    self.fighters[i].state_frame = 0;
                    self.fighters[i].vx = 0.0;
                }
            }
        } else {
            self.fighters[i].y = new_y;
            // Walked off platform edge?
            if self.fighters[i].on_ground && new_y > self.map.floor_y + 1.0 {
                let on_any_plat = self.map.platforms.iter().any(|p| {
                    new_x >= p.x_min && new_x <= p.x_max && (new_y - p.y).abs() < 2.0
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
                        self.projectiles[a].alive = false;
                        self.projectiles[b].alive = false;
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
            // Check single-hit vs multi-hit interval
            let can_hit_now = if spec.hit_interval > 0 {
                self.fighters[attacker].last_hit_frame == 0
                    || sf >= self.fighters[attacker].last_hit_frame + spec.hit_interval
            } else {
                !self.fighters[attacker].melee_contact
            };
            if !can_hit_now {
                continue;
            }
            // Throw is deliberately a whiffable attack intent. Startup and policy
            // masks do not consult live enemy state; only actual contact resolves a grab.
            if spec.is_throw && (!self.fighters[defender].on_ground
                || self.fighters[defender].state == FighterStateKind::Hitstun
                || (self.fighters[defender].x - self.fighters[attacker].x) * self.fighters[attacker].facing <= 0.0) {
                continue;
            }
            if let Some(hb) = self.fighters[attacker].active_hitbox(&self.fighter_cfgs[attacker]) {
                if hb.intersects(&hurtboxes[defender]) {
                    let is_bisha = spec.qi_cost >= self.rules.bisha_qi_cost;
                    // For multi-hit moves, hold opponent in hitstun on intermediate hits and
                    // deliver full knockback/knockdown on the final active window.
                    let is_intermediate_multihit =
                        spec.hit_interval > 0 && (sf + spec.hit_interval < spec.startup + spec.active);
                    let kb_x = if is_intermediate_multihit {
                        spec.knockback_x * 0.25
                    } else {
                        spec.knockback_x
                    };
                    let kb_y = if is_intermediate_multihit {
                        spec.knockback_y * 0.25
                    } else {
                        spec.knockback_y
                    };
                    let kd = if is_intermediate_multihit {
                        false
                    } else {
                        spec.is_knockdown
                    };
                    hits.push(PendingHit {
                        target_idx: defender,
                        attacker_idx: attacker,
                        source_move: m_idx,
                        source_cast: self.fighters[attacker].cast_id,
                        source_x: self.fighters[attacker].x,
                        source_vx: self.fighters[attacker].facing,
                        is_projectile: false,
                        projectile_id: None,
                        damage: spec.damage,
                        hitstun: spec.hitstun,
                        blockstun: spec.blockstun,
                        guard_damage: spec.guard_damage,
                        knockback_x: kb_x,
                        knockback_y: kb_y,
                        qi_gain_hit: spec.qi_gain_hit,
                        qi_gain_block: spec.qi_gain_block,
                        breaks_guard: spec.breaks_guard || spec.strong_guard_break,
                        strong_guard_break: spec.strong_guard_break,
                        is_throw: spec.is_throw,
                        is_knockdown: kd,
                        no_escape: spec.no_escape,
                        is_bisha_or_super: is_bisha,
                        attacker_facing: self.fighters[attacker].facing,
                    });
                }
            }
        }

        // Projectile hits
        for p in &self.projectiles {
            if !p.alive || p.has_hit_target {
                continue;
            }
            let defender = 1 - p.owner;
            if !self.fighters[defender].can_receive_hit() { continue; }
            if p.aabb().intersects(&hurtboxes[defender]) {
                hits.push(PendingHit {
                    target_idx: defender,
                    attacker_idx: p.owner,
                    source_move: p.source_move,
                    source_cast: p.source_cast,
                    source_x: p.x,
                    source_vx: p.vx,
                    is_projectile: true,
                    projectile_id: Some(p.id),
                    damage: p.damage,
                    hitstun: p.hitstun,
                    blockstun: p.blockstun,
                    guard_damage: p.guard_damage,
                    knockback_x: p.knockback_x,
                    knockback_y: p.knockback_y,
                    qi_gain_hit: p.qi_gain_hit,
                    qi_gain_block: p.qi_gain_block,
                    breaks_guard: p.breaks_guard,
                    strong_guard_break: p.strong_guard_break,
                    is_throw: false,
                    is_knockdown: p.is_knockdown,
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
        self.character_contact(i, hit.source_move, hit.source_cast);
        let f = &mut self.fighters[i];
        if f.state == FighterStateKind::Attack && f.current_move_idx == Some(hit.source_move)
            && f.cast_id == hit.source_cast {
            if blocked { f.move_was_blocked = true; } else { f.move_has_hit = true; }
            if !hit.is_projectile {
                f.melee_contact = true;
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

        let throw_contact = [0, 1].map(|i| hits.iter().any(|h| h.target_idx == i && h.is_throw));
        let mut counter_consumed = [false; 2];
        let mut guard_broken_now = [false; 2];
        for hit in hits {
            let def = hit.target_idx;
            let atk = hit.attacker_idx;

            // Mark/destroy projectile on contact
            if let Some(pid) = hit.projectile_id {
                if let Some(p) = self.projectiles.iter_mut().find(|p| p.id == pid) {
                    if p.piercing {
                        p.has_hit_target = true;
                    } else {
                        p.alive = false;
                    }
                }
            }

            if !self.fighters[def].can_receive_hit() || counter_consumed[def] || guard_broken_now[def]
                || (throw_contact[def] && !hit.is_throw) { continue; }

            // 1. Check Counter Stance (e.g., Sasuke Chidori Nagashi SU!)
            if !hit.is_throw && pre_counter[def] {
                if let Some(f_idx) = pre_counter_followup[def] {
                    counter_consumed[def] = true;
                    self.fighters[def].counters_triggered += 1;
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

            // 2. Check Guard (front block vs back-hit guard break!)
            let is_guarding = pre_guard[def];
            // Determine attack incoming direction relative to defender facing
            let from_front = if hit.is_projectile {
                // Projectile travelling right (+vx) hits defender's front if defender faces left (-1)
                (hit.source_vx * pre_facing[def]) < 0.0
            } else {
                ((hit.source_x - pre_x[def]) * pre_facing[def]) >= -6.0
            };

            if is_guarding && !hit.is_throw && !hit.breaks_guard && from_front {
                // Blocked!
                self.spend_stamina(def, hit.guard_damage);
                self.fighters[def].blocks_performed += 1;
                if self.fighters[def].ghost_chain_count == 0 {
                    self.fighters[atk].qi = (self.fighters[atk].qi + hit.qi_gain_block).min(self.rules.max_qi);
                }
                self.fighters[def].qi =
                    (self.fighters[def].qi + hit.qi_gain_block * 0.6).min(self.rules.max_qi);
                self.register_contact(&hit, true);
                self.fighters[def].blocked_by_cast = Some(hit.source_cast);

                // Super chip damage (tiny 5% chip, non-lethal)
                if hit.is_bisha_or_super && self.fighters[def].hp > 1.0 {
                    let chip = (hit.damage * 0.05).min(self.fighters[def].hp - 1.0);
                    self.fighters[def].hp -= chip;
                    self.fighters[atk].total_damage_dealt += chip;
                }

                if self.fighters[def].stamina <= 0.0 {
                    // One break per defender per tick, even if a volley empties their shield.
                    guard_broken_now[def] = true;
                    self.fighters[def].state = FighterStateKind::GuardBreak;
                    self.fighters[def].state_frame = 0;
                    self.fighters[def].stun_remaining = self.rules.guard_break_stun_frames;
                    self.fighters[def].stamina_overload = true;
                    self.fighters[def].vx = hit.attacker_facing * (hit.knockback_x * 0.7);
                    self.fighters[atk].guard_breaks_inflicted += 1;
                    events.push(format!("p{}_guard_break", def + 1));
                } else {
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

            // 3. Super armor check (takes 80% dmg, doesn't flinch unless throw/super)
            if !hit.is_throw && !hit.is_bisha_or_super && pre_armor[def] {
                let dmg = hit.damage * 0.8;
                self.fighters[def].hp = (self.fighters[def].hp - dmg).max(0.0);
                self.fighters[atk].total_damage_dealt += dmg;
                self.register_contact(&hit, false);
                events.push(format!("p{}_armor_absorb", def + 1));
                continue;
            }

            // 4. Clean Hit with Infinite Combo Protection & Scaling!
            let was_in_combo = matches!(
                self.fighters[def].state,
                FighterStateKind::Hitstun | FighterStateKind::GuardBreak
            );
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
            let final_hitstun = ((hit.hitstun as f32) * stun_scale).round().max(6.0) as u32;

            self.fighters[def].hp = (self.fighters[def].hp - final_dmg).max(0.0);
            self.fighters[atk].total_damage_dealt += final_dmg;
            self.fighters[atk].hits_landed += 1;
            self.fighters[atk].current_combo_dealt = combo_count;
            if combo_count > self.fighters[atk].max_combo_dealt {
                self.fighters[atk].max_combo_dealt = combo_count;
            }

            // Qi gain
            if ghosts == 0 {
                self.fighters[atk].qi = (self.fighters[atk].qi + hit.qi_gain_hit).min(self.rules.max_qi);
            }
            self.fighters[def].qi =
                (self.fighters[def].qi + hit.qi_gain_hit * 0.55).min(self.rules.max_qi);

            self.fighters[def].combo_hits_taken = combo_count;
            self.fighters[def].combo_stun_meter += final_hitstun as f32;
            self.fighters[def].current_move_idx = None;
            self.fighters[def].move_has_hit = false;
            self.fighters[def].move_was_blocked = false;
            self.fighters[def].hit_no_escape = hit.no_escape || hit.breaks_guard || hit.is_bisha_or_super;
            self.fighters[def].combo_escape_locked |= hit.is_throw || hit.strong_guard_break;
            self.fighters[def].ghost_landing_lag = false;

            let hit_limit_triggered = self.rules.infinite_combo_protection
                && !hit.is_bisha_or_super
                && (combo_count >= self.rules.combo_max_hits
                    || self.fighters[def].combo_stun_meter >= self.rules.combo_max_stun_meter);

            let kb_dir = hit.attacker_facing;
            if hit.is_knockdown || hit_limit_triggered {
                self.fighters[def].state = FighterStateKind::Knockdown;
                self.fighters[def].state_frame = 0;
                self.fighters[def].stun_remaining = 0;
                self.fighters[def].vx = kb_dir * hit.knockback_x.max(10.0);
                self.fighters[def].vy = hit.knockback_y.max(7.5);
                self.fighters[def].on_ground = false;
                if hit_limit_triggered {
                    self.fighters[def].knockdown_protected = true;
                    self.fighters[def].invuln_frames = 22;
                    events.push(format!("p{}_combo_limit_protection", def + 1));
                } else {
                    events.push(format!("p{}_knockdown", def + 1));
                }
            } else {
                self.fighters[def].state = FighterStateKind::Hitstun;
                self.fighters[def].state_frame = 0;
                self.fighters[def].stun_remaining = final_hitstun;
                self.fighters[def].vx = kb_dir * hit.knockback_x;
                if hit.knockback_y > 0.5 {
                    self.fighters[def].vy = hit.knockback_y;
                    self.fighters[def].on_ground = false;
                }
                events.push(format!("p{}_hit", def + 1));
            }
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
