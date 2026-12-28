use crate::config::{CompiledFighter, HurtType, MapConfig, RulesConfig};
use serde::{Deserialize, Serialize};

pub const NUM_ACTIONS: usize = 21;
pub const OBS_DIM: usize = 84;
pub const MAX_OBS_PROJECTILES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    Noop = 0,
    MoveLeft = 1,
    MoveRight = 2,
    Jump = 3,
    JumpDown = 4,
    Guard = 5,
    Dash = 6,
    Attack = 7,
    SkillDown = 8,
    SkillUp = 9,
    Ranged = 10,
    SkillSpecialDown = 11,
    SkillSpecialUp = 12,
    Throw = 13,
    Bisha = 14,
    BishaUp = 15,
    BishaSuper = 16,
    GhostRise = 17,
    Escape = 18,
    GhostDown = 19,
    ThrowSkill = 20,
}

impl Action {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Action::MoveLeft,
            2 => Action::MoveRight,
            3 => Action::Jump,
            4 => Action::JumpDown,
            5 => Action::Guard,
            6 => Action::Dash,
            7 => Action::Attack,
            8 => Action::SkillDown,
            9 => Action::SkillUp,
            10 => Action::Ranged,
            11 => Action::SkillSpecialDown,
            12 => Action::SkillSpecialUp,
            13 => Action::Throw,
            14 => Action::Bisha,
            15 => Action::BishaUp,
            16 => Action::BishaSuper,
            17 => Action::GhostRise,
            18 => Action::Escape,
            19 => Action::GhostDown,
            20 => Action::ThrowSkill,
            _ => Action::Noop,
        }
    }

    pub fn mirror_horizontal(self) -> Self {
        match self {
            Action::MoveLeft => Action::MoveRight,
            Action::MoveRight => Action::MoveLeft,
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum FighterStateKind {
    Idle = 0,
    Walk = 1,
    Jump = 2,
    Dash = 3,
    Guard = 4,
    Attack = 5,
    Hitstun = 6,
    Blockstun = 7,
    GuardBreak = 8,
    Knockdown = 9,
    Wakeup = 10,
    Substitution = 11,
    ReiatsuBurst = 12,
    GhostStep = 13,
}

/// Sub-phases inside `FighterStateKind::Knockdown` matching 5DPLAY 3.7 `FighterHurtFlyType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum KnockdownPhase {
    #[default]
    None = 0,
    /// Airborne launch (`HURT_FLY_ING`): juggleable once `be_hit_gap == 0` unless `knockdown_protected`.
    AirFly = 1,
    /// Floor bounce (`HURT_DOWN_TAN`): opens fast-wakeup window, invulnerable.
    Bounce = 2,
    /// Lying on floor (`HURT_FLY_LIE`): invulnerable until `Wakeup`.
    Lie = 3,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl Aabb {
    pub fn from_center(cx: f32, cy: f32, w: f32, h: f32) -> Self {
        Self {
            x1: cx - w * 0.5,
            y1: cy - h * 0.5,
            x2: cx + w * 0.5,
            y2: cy + h * 0.5,
        }
    }

    pub fn intersects(&self, other: &Aabb) -> bool {
        self.x1 < other.x2 && self.x2 > other.x1 && self.y1 < other.y2 && self.y2 > other.y1
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FighterRuntime {
    pub roster_index: usize,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub facing: f32, // +1.0 right, -1.0 left
    pub hp: f32,
    pub max_hp: f32,
    pub stamina: f32,
    pub stamina_overload: bool,
    #[serde(default)]
    pub stamina_delay: u32,
    pub qi: f32,
    pub escape_cd: u32,
    pub jumps_left: u8,
    pub on_ground: bool,
    pub drop_through_timer: u32,
    pub state: FighterStateKind,
    pub state_frame: u32,
    pub stun_remaining: u32,
    pub invuln_frames: u32,
    #[serde(default)]
    pub be_hit_gap: u32,
    #[serde(default)]
    pub knockdown_phase: KnockdownPhase,
    #[serde(default)]
    pub hurt_fly_min_frames: u32,
    #[serde(default)]
    pub hurt_y_max: f32,
    #[serde(default)]
    pub is_heavy_down: bool,
    #[serde(default)]
    pub lie_frames_remaining: u32,
    #[serde(default)]
    pub fast_wakeup_window: u32,
    #[serde(default)]
    pub combo_damage_taken: f32,
    #[serde(default)]
    pub cast_hits_dealt: u32,
    #[serde(default)]
    pub super_armor_timer: u32,
    pub current_move_idx: Option<usize>,
    /// Unique per fighter and reset; missiles retain this ID after a move ends.
    pub cast_id: u64,
    pub melee_contact: bool,
    pub blocked_by_cast: Option<u64>,
    pub skill_casts_taken: Vec<(usize, u64)>,
    pub ghost_chain_count: u32,
    pub combo_escape_locked: bool,
    pub knockdown_protected: bool,
    pub guard_release_left: u32,
    pub ghost_dash_window: u8,
    pub guard_side: f32,
    pub ghost_landing_lag: bool,
    pub ghost_lunge_dir: f32,
    /// Age of a measured grounded rise while it remains uninterrupted.
    pub rise_age: Option<u32>,
    #[serde(default)]
    pub ghost_diving: bool,
    pub move_has_hit: bool,
    pub move_was_blocked: bool,
    pub last_hit_frame: u32,
    pub last_hit_damage: f32,
    pub hit_no_escape: bool,
    pub combo_hits_taken: u32,
    pub combo_stun_meter: f32,
    pub dash_dir: f32,
    pub last_action: u8,
    // Match telemetry stats
    pub total_damage_dealt: f32,
    pub hits_landed: u32,
    pub max_combo_dealt: u32,
    pub current_combo_dealt: u32,
    pub blocks_performed: u32,
    pub ghost_steps_used: u32,
    pub escapes_used: u32,
    pub counters_triggered: u32,
    pub guard_breaks_inflicted: u32,
}

impl FighterRuntime {
    /// Full number of jump actions currently modelled for every roster fighter.
    pub(crate) const FULL_JUMPS: u8 = 2;

    pub fn new(fighter: &CompiledFighter, rules: &RulesConfig, spawn_x: f32, facing: f32) -> Self {
        Self {
            roster_index: fighter.roster_index,
            x: spawn_x,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            facing,
            hp: fighter.config.max_hp * rules.hp_multiplier,
            max_hp: fighter.config.max_hp * rules.hp_multiplier,
            stamina: rules.max_stamina,
            stamina_overload: false,
            stamina_delay: 0,
            qi: rules.initial_qi,
            escape_cd: 0,
            jumps_left: Self::FULL_JUMPS,
            on_ground: true,
            drop_through_timer: 0,
            state: FighterStateKind::Idle,
            state_frame: 0,
            stun_remaining: 0,
            invuln_frames: 0,
            be_hit_gap: 0,
            knockdown_phase: KnockdownPhase::None,
            hurt_fly_min_frames: 0,
            hurt_y_max: 0.0,
            is_heavy_down: false,
            lie_frames_remaining: 0,
            fast_wakeup_window: 0,
            combo_damage_taken: 0.0,
            cast_hits_dealt: 0,
            super_armor_timer: 0,
            current_move_idx: None,
            cast_id: 0,
            melee_contact: false,
            blocked_by_cast: None,
            skill_casts_taken: Vec::with_capacity(8),
            ghost_chain_count: 0,
            combo_escape_locked: false,
            knockdown_protected: false,
            guard_release_left: 0,
            ghost_dash_window: 0,
            guard_side: 0.0,
            ghost_landing_lag: false,
            ghost_lunge_dir: 0.0,
            rise_age: None,
            ghost_diving: false,
            move_has_hit: false,
            move_was_blocked: false,
            last_hit_frame: 0,
            last_hit_damage: 0.0,
            hit_no_escape: false,
            combo_hits_taken: 0,
            combo_stun_meter: 0.0,
            dash_dir: facing,
            last_action: 0,
            total_damage_dealt: 0.0,
            hits_landed: 0,
            max_combo_dealt: 0,
            current_combo_dealt: 0,
            blocks_performed: 0,
            ghost_steps_used: 0,
            escapes_used: 0,
            counters_triggered: 0,
            guard_breaks_inflicted: 0,
        }
    }

    pub fn hurtbox(&self, fighter: &CompiledFighter) -> Aabb {
        let half_w = fighter.config.body_width * 0.5;
        Aabb {
            x1: self.x - half_w,
            y1: self.y,
            x2: self.x + half_w,
            y2: self.y + fighter.config.body_height,
        }
    }

    pub fn active_hitbox(&self, fighter: &CompiledFighter) -> Option<Aabb> {
        if self.state != FighterStateKind::Attack {
            return None;
        }
        let m_idx = self.current_move_idx?;
        let m = &fighter.moves[m_idx].spec;
        let hb = m.hitbox.as_ref()?;
        if m.active == 0 {
            return None;
        }
        if self.state_frame >= m.startup && self.state_frame < m.startup + m.active {
            let cx = self.x + hb.ox * self.facing;
            let cy = self.y + hb.oy;
            Some(Aabb::from_center(cx, cy, hb.w, hb.h))
        } else {
            None
        }
    }

    pub fn in_counter_window(&self, fighter: &CompiledFighter) -> bool {
        if self.state != FighterStateKind::Attack {
            return false;
        }
        if let Some(m_idx) = self.current_move_idx {
            let [s, e] = fighter.moves[m_idx].spec.counter_frames;
            if e > 0 && self.state_frame >= s && self.state_frame <= e {
                return true;
            }
        }
        false
    }

    pub fn in_super_armor(&self, fighter: &CompiledFighter) -> bool {
        if self.state != FighterStateKind::Attack {
            return false;
        }
        if let Some(m_idx) = self.current_move_idx {
            let [s, e] = fighter.moves[m_idx].spec.super_armor_frames;
            if e > 0 && self.state_frame >= s && self.state_frame <= e {
                return true;
            }
        }
        false
    }

    pub fn in_super_steel(&self, fighter: &CompiledFighter) -> bool {
        if self.super_armor_timer > 0 {
            return true;
        }
        if self.state != FighterStateKind::Attack {
            return false;
        }
        if let Some(m_idx) = self.current_move_idx {
            let [s, e] = fighter.moves[m_idx].spec.super_steel_frames;
            if e > 0 && self.state_frame >= s && self.state_frame <= e {
                return true;
            }
        }
        false
    }

    pub fn can_receive_hit(&self) -> bool {
        if self.invuln_frames > 0
            || self.be_hit_gap > 0
            || self.state == FighterStateKind::Wakeup
        {
            return false;
        }
        if self.state == FighterStateKind::Knockdown {
            // Protected knockdown is invulnerable everywhere; ordinary Knockdown is
            // invulnerable on Bounce/Lie (or legacy None), while AirFly stays juggleable!
            return !self.knockdown_protected
                && self.knockdown_phase == KnockdownPhase::AirFly;
        }
        true
    }

    /// Shared sports/live eligibility for BOTH atomic directional moves.
    /// A contact is not required. No target observations enter this predicate.
    pub fn can_ghost_step(&self, rules: &RulesConfig, cfg: &CompiledFighter) -> bool {
        if !rules.allow_ghost_step || self.guard_release_left > 0
            || self.qi < rules.ghost_step_min_qi.max(rules.ghost_step_qi_cost)
            || self.stamina_overload { return false; }
        match self.state {
            FighterStateKind::Idle | FighterStateKind::Walk |
            FighterStateKind::Jump | FighterStateKind::Guard => true,
            // Active ordinary moves, including a whiff, can be cancelled.
            // Supers, hit/block stun, knockdown, wakeup and other locked states cannot.
            FighterStateKind::Attack => self.current_move_idx
                .and_then(|idx| cfg.moves.get(idx))
                .is_some_and(|mv| !(mv.spec.is_throw && self.cast_hits_dealt > 0) && !matches!(mv.spec.id.as_str(),
                    "bisha" | "air_bisha" | "bisha_up" | "bisha_super")),
            _ => false,
        }
    }

    pub fn can_escape(&self, rules: &RulesConfig) -> bool {
        rules.allow_special_escape
            && self.state == FighterStateKind::Hitstun
            && !self.hit_no_escape
            && !self.combo_escape_locked
            // Next input is dispatched after cooldowns tick.
            && self.escape_cd <= 1
            && self.qi >= rules.escape_qi_cost
            && self.stamina >= rules.escape_min_stamina
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectileRuntime {
    pub id: u32,
    pub owner: usize, // 0 or 1
    pub source_move: usize,
    pub source_cast: u64,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub w: f32,
    pub h: f32,
    pub ttl: u32,
    pub damage: f32,
    pub hitstun: u32,
    pub blockstun: u32,
    pub guard_damage: f32,
    pub knockback_x: f32,
    pub knockback_y: f32,
    pub qi_gain_hit: f32,
    pub qi_gain_block: f32,
    pub hit_damages: Vec<f32>,
    pub breaks_guard: bool,
    pub breaks_guard_from_hit: u32,
    pub strong_guard_break: bool,
    pub anti_guard: bool,
    pub is_knockdown: bool,
    pub hurt_type: HurtType,
    pub direct_down_frames: u32,
    pub no_escape: bool,
    pub is_super: bool,
    pub piercing: bool,
    pub hit_interval: u32,
    pub max_hits: u32,
    pub hits_landed: u32,
    pub last_hit_frame: u32,
    pub hit_vx: Option<f32>,
    pub hit_vy: Option<f32>,
    pub hp: f32,
    pub hp_max: f32,
    pub has_hit_target: bool,
    pub color: String,
    pub alive: bool,
}

impl ProjectileRuntime {
    pub fn aabb(&self) -> Aabb {
        Aabb::from_center(self.x, self.y, self.w, self.h)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FighterSnapshot {
    pub roster_index: usize,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub facing: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub stamina: f32,
    pub stamina_overload: bool,
    pub qi: f32,
    pub escape_cd: u32,
    pub jumps_left: u8,
    pub on_ground: bool,
    pub state: u8,
    pub state_frame: u32,
    pub stun_remaining: u32,
    pub invuln_frames: u32,
    pub in_counter_window: bool,
    pub current_move_id: i32,
    pub current_move_name: String,
    #[serde(default)]
    pub cast_id: u64,
    #[serde(default)]
    pub ghost_chain_count: u32,
    #[serde(default)]
    pub combo_escape_locked: bool,
    #[serde(default)]
    pub knockdown_protected: bool,
    #[serde(default)]
    pub knockdown_phase: u8,
    pub move_remaining_frames: u32,
    pub move_has_hit_or_blocked: bool,
    pub can_ghost_step: bool,
    pub can_escape: bool,
    pub combo_hits_taken: u32,
    pub combo_stun_meter: f32,
    pub last_action: u8,
    pub hurtbox: Aabb,
    pub hitbox: Option<Aabb>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectileSnapshot {
    pub id: u32,
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub w: f32,
    pub h: f32,
    pub is_super: bool,
    pub color: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameSnapshot {
    pub frame: u32,
    pub fighters: [FighterSnapshot; 2],
    pub projectiles: Vec<ProjectileSnapshot>,
    pub events: Vec<String>,
}

impl FighterSnapshot {
    pub fn from_runtime(
        rt: &FighterRuntime,
        cfg: &CompiledFighter,
        rules: &RulesConfig,
    ) -> Self {
        let (move_id, move_name, move_rem) = if rt.state == FighterStateKind::Attack {
            if let Some(m_idx) = rt.current_move_idx {
                let cm = &cfg.moves[m_idx];
                let rem = cm.spec.total_frames.saturating_sub(rt.state_frame);
                (cm.id_num, cm.spec.id.clone(), rem)
            } else {
                (-1, String::new(), 0)
            }
        } else {
            (-1, String::new(), 0)
        };

        Self {
            roster_index: rt.roster_index,
            x: rt.x,
            y: rt.y,
            vx: rt.vx,
            vy: rt.vy,
            facing: rt.facing,
            hp: rt.hp,
            max_hp: rt.max_hp,
            stamina: rt.stamina,
            stamina_overload: rt.stamina_overload,
            qi: rt.qi,
            escape_cd: rt.escape_cd,
            jumps_left: rt.jumps_left,
            on_ground: rt.on_ground,
            state: rt.state as u8,
            state_frame: rt.state_frame,
            stun_remaining: rt.stun_remaining,
            invuln_frames: rt.invuln_frames,
            in_counter_window: rt.in_counter_window(cfg),
            current_move_id: move_id,
            current_move_name: move_name,
            cast_id: rt.cast_id,
            ghost_chain_count: rt.ghost_chain_count,
            combo_escape_locked: rt.combo_escape_locked,
            knockdown_protected: rt.knockdown_protected,
            knockdown_phase: rt.knockdown_phase as u8,
            move_remaining_frames: move_rem,
            move_has_hit_or_blocked: rt.move_has_hit || rt.move_was_blocked,
            can_ghost_step: rt.can_ghost_step(rules, cfg),
            can_escape: rt.can_escape(rules),
            combo_hits_taken: rt.combo_hits_taken,
            combo_stun_meter: rt.combo_stun_meter,
            last_action: rt.last_action,
            hurtbox: rt.hurtbox(cfg),
            hitbox: rt.active_hitbox(cfg),
        }
    }
}

pub fn build_observation(
    current: &FrameSnapshot,
    delayed: &FrameSnapshot,
    player_idx: usize,
    mirror_p2: bool,
    rules: &RulesConfig,
    map: &MapConfig,
) -> [f32; OBS_DIM] {
    let mut obs = [0.0f32; OBS_DIM];
    let opp_idx = 1 - player_idx;
    let do_mirror = mirror_p2 && player_idx == 1;

    let map_x = |x: f32| if do_mirror { map.width - x } else { x };
    let map_vx = |vx: f32| if do_mirror { -vx } else { vx };
    let map_face = |f: f32| if do_mirror { -f } else { f };

    let me = &current.fighters[player_idx];
    let opp = &delayed.fighters[opp_idx];

    let me_x = map_x(me.x);
    let opp_x = map_x(opp.x);

    // 0..4 Global (canonical 1200px scale for rel_dx so melee/projectile reach is map-width invariant)
    const CANONICAL_DIST_SCALE: f32 = 1200.0;
    let time_rem = rules.round_time_frames.saturating_sub(current.frame) as f32;
    obs[0] = if rules.round_time_frames == 0 { 1.0 } else { time_rem / rules.round_time_frames as f32 };
    obs[1] = (rules.obs_delay_frames as f32) / 60.0;
    obs[2] = (opp_x - me_x) / CANONICAL_DIST_SCALE;
    obs[3] = (opp.y - me.y) / 300.0;

    // Helper to pack 28 fighter floats
    let pack_fighter = |out: &mut [f32], f: &FighterSnapshot| {
        out[0] = map_x(f.x) / map.width;
        out[1] = f.y / 300.0;
        out[2] = map_vx(f.vx) / 25.0;
        out[3] = f.vy / 25.0;
        out[4] = map_face(f.facing);
        out[5] = f.hp / f.max_hp.max(1.0);
        out[6] = f.stamina / rules.max_stamina.max(1.0);
        out[7] = if f.stamina_overload { 1.0 } else { 0.0 };
        out[8] = f.qi / rules.max_qi.max(1.0);
        out[9] = if f.can_ghost_step { 1.0 } else { 0.0 };
        out[10] = if f.can_escape { 1.0 } else { 0.0 };
        out[11] = (f.escape_cd as f32) / (rules.escape_cooldown_frames as f32).max(1.0);
        out[12] = if f.on_ground { 1.0 } else { 0.0 };
        out[13] = (f.jumps_left as f32) / (FighterRuntime::FULL_JUMPS as f32);
        out[14] = (f.state as f32) / 14.0;
        out[15] = (f.state_frame as f32).min(60.0) / 60.0;
        out[16] = (f.stun_remaining as f32).min(40.0) / 40.0;
        out[17] = (f.invuln_frames as f32).min(20.0) / 20.0;
        out[18] = if f.in_counter_window { 1.0 } else { 0.0 };
        out[19] = (f.current_move_id as f32) / 18.0;
        out[20] = (f.move_remaining_frames as f32).min(50.0) / 50.0;
        out[21] = if f.move_has_hit_or_blocked { 1.0 } else { 0.0 };
        out[22] = (f.combo_hits_taken as f32) / (rules.combo_max_hits as f32).max(1.0);
        out[23] = (f.combo_stun_meter / rules.combo_max_stun_meter.max(1.0)).min(1.0);
        if f.roster_index < 4 {
            out[24 + f.roster_index] = 1.0;
        }
    };

    pack_fighter(&mut obs[4..32], me);
    pack_fighter(&mut obs[32..60], opp);

    // Collect projectiles: own from current frame, opponent's from delayed frame!
    let mut visible_projs: Vec<(u8, f32, &ProjectileSnapshot)> = Vec::new();
    for p in &delayed.projectiles {
        if p.owner == opp_idx {
            let px = map_x(p.x);
            let dist = ((px - me_x).powi(2) + (p.y - me.y).powi(2)).sqrt();
            visible_projs.push((0, dist, p)); // Priority 0 = enemy threats first
        }
    }
    for p in &current.projectiles {
        if p.owner == player_idx {
            let px = map_x(p.x);
            let dist = ((px - me_x).powi(2) + (p.y - me.y).powi(2)).sqrt();
            visible_projs.push((1, dist, p));
        }
    }
    visible_projs.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    for (slot, (_, _, p)) in visible_projs.iter().take(MAX_OBS_PROJECTILES).enumerate() {
        let base = 60 + slot * 6;
        let px = map_x(p.x);
        obs[base] = 1.0;
        obs[base + 1] = if p.owner == opp_idx { 1.0 } else { -1.0 };
        obs[base + 2] = (px - me_x) / CANONICAL_DIST_SCALE;
        obs[base + 3] = (p.y - me.y) / 300.0;
        obs[base + 4] = map_vx(p.vx) / 25.0;
        obs[base + 5] = p.vy / 25.0;
    }

    // Guarantee finite, bounded values matching Gymnasium Box(-2.0, 2.0)
    for v in &mut obs {
        if !v.is_finite() {
            *v = 0.0;
        } else {
            *v = v.clamp(-2.0, 2.0);
        }
    }

    obs
}
