use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

fn default_ghost_scales() -> [f32; 3] { [0.7, 0.4, 0.0] }
fn one_frame() -> u32 { 1 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulesConfig {
    pub ruleset_id: String,
    pub name: String,
    pub fps: u32,
    pub round_time_frames: u32,
    pub hp_multiplier: f32,
    pub obs_delay_frames: usize,
    pub obs_delay_ms: u32,
    pub auto_direct: bool,
    pub combo_burden: bool,
    pub allow_bankai: bool,
    pub allow_assist: bool,
    pub allow_ghost_step: bool,
    #[serde(default)]
    pub training_mode: bool,
    #[serde(default = "default_ghost_scales")]
    pub ghost_chain_damage_scales: [f32; 3],
    #[serde(default = "one_frame")]
    pub guard_startup_frames: u32,
    #[serde(default = "one_frame")]
    pub guard_release_frames: u32,
    pub allow_special_escape: bool,
    pub infinite_combo_protection: bool,
    pub initial_qi: f32,
    pub max_qi: f32,
    pub bisha_qi_cost: f32,
    pub super_bisha_qi_cost: f32,
    pub ghost_step_min_qi: f32,
    pub ghost_step_qi_cost: f32,
    pub ghost_step_stamina_cost: f32,
    pub ghost_step_distance: f32,
    pub ghost_step_invuln_frames: u32,
    pub max_stamina: f32,
    pub stamina_overload_threshold: f32,
    pub stamina_regen_normal: f32,
    pub stamina_regen_overload: f32,
    pub dash_stamina_cost: f32,
    pub escape_stamina_cost: f32,
    pub escape_cooldown_frames: u32,
    pub reiatsu_burst_damage: f32,
    pub reiatsu_burst_radius: f32,
    pub reiatsu_burst_invuln_frames: u32,
    pub substitution_behind_dist: f32,
    pub substitution_special_frames: u32,
    pub substitution_invuln_frames: u32,
    pub substitution_dash_cancel_start: u32,
    pub substitution_stamina_refund: f32,
    pub guard_break_stun_frames: u32,
    pub combo_max_hits: u32,
    pub combo_max_stun_meter: f32,
    pub combo_damage_decay_per_hit: f32,
    pub combo_min_damage_scale: f32,
    pub combo_stun_decay_per_hit: f32,
    pub combo_min_stun_scale: f32,
    pub knockdown_frames: u32,
    pub wakeup_invuln_frames: u32,
    pub fast_wakeup_stamina_cost: f32,
    pub gravity: f32,
    pub max_fall_speed: f32,
    pub body_push_min_dist: f32,
    #[serde(default)]
    pub spawn_jitter_x: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlatformSpec {
    pub x_min: f32,
    pub x_max: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapConfig {
    pub map_id: String,
    pub name: String,
    pub width: f32,
    pub floor_y: f32,
    pub ceiling_y: f32,
    pub spawn_p1_x: f32,
    pub spawn_p2_x: f32,
    pub platforms: Vec<PlatformSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HitboxSpec {
    pub ox: f32,
    pub oy: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectileSpec {
    pub spawn_frame: u32,
    pub ox: f32,
    pub oy: f32,
    pub w: f32,
    pub h: f32,
    pub vx: f32,
    pub vy: f32,
    pub ttl: u32,
    pub damage: f32,
    pub hitstun: u32,
    pub blockstun: u32,
    pub guard_damage: f32,
    pub knockback_x: f32,
    pub knockback_y: f32,
    pub qi_gain_hit: f32,
    pub qi_gain_block: f32,
    pub breaks_guard: bool,
    /// Explicit strong-break class: ordinary guard-breaking strikes only lock their own hit.
    #[serde(default)]
    pub strong_guard_break: bool,
    pub is_knockdown: bool,
    pub no_escape: bool,
    pub is_super: bool,
    pub piercing: bool,
    pub color: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveSpec {
    pub id: String,
    pub total_frames: u32,
    pub startup: u32,
    pub active: u32,
    pub qi_cost: f32,
    pub stamina_cost: f32,
    pub air_only: bool,
    pub ground_only: bool,
    pub move_vx: f32,
    pub move_vy: f32,
    pub move_start_frame: u32,
    pub move_end_frame: u32,
    pub hitbox: Option<HitboxSpec>,
    pub damage: f32,
    pub hitstun: u32,
    pub blockstun: u32,
    pub guard_damage: f32,
    pub knockback_x: f32,
    pub knockback_y: f32,
    pub qi_gain_hit: f32,
    pub qi_gain_block: f32,
    pub breaks_guard: bool,
    /// Explicit strong-break class: ordinary guard-breaking strikes only lock their own hit.
    #[serde(default)]
    pub strong_guard_break: bool,
    pub is_throw: bool,
    pub is_knockdown: bool,
    pub no_escape: bool,
    pub deflects_projectiles: bool,
    #[serde(default)]
    pub hit_interval: u32,
    pub invuln_frames: [u32; 2],
    pub super_armor_frames: [u32; 2],
    pub counter_frames: [u32; 2],
    pub counter_followup: Option<String>,
    pub cancel_on_hit: Vec<String>,
    pub cancel_on_block: Vec<String>,
    pub cancel_window: [u32; 2],
    pub projectiles: Vec<ProjectileSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Faction {
    Bleach,
    Naruto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FighterConfig {
    pub id: String,
    pub name: String,
    pub name_en: String,
    pub archetype: String,
    pub faction: Faction,
    pub color: String,
    pub accent_color: String,
    pub max_hp: f32,
    pub walk_speed: f32,
    pub air_drift_speed: f32,
    pub jump_velocity: f32,
    pub dash_speed: f32,
    pub dash_frames: u32,
    pub dash_invuln_frames: u32,
    pub body_width: f32,
    pub body_height: f32,
    pub moves: HashMap<String, MoveSpec>,
}

#[derive(Debug, Clone)]
pub struct CompiledMove {
    pub id_num: i32,
    pub spec: MoveSpec,
    pub cancel_hit_indices: Vec<usize>,
    pub cancel_block_indices: Vec<usize>,
    pub counter_followup_idx: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CompiledFighter {
    pub roster_index: usize,
    pub config: FighterConfig,
    pub moves: Vec<CompiledMove>,
    pub move_name_to_idx: HashMap<String, usize>,
}

impl CompiledFighter {
    pub fn compile(roster_index: usize, config: FighterConfig) -> Self {
        let mut names: Vec<String> = config.moves.keys().cloned().collect();
        names.sort();
        let mut move_name_to_idx = HashMap::new();
        for (idx, name) in names.iter().enumerate() {
            move_name_to_idx.insert(name.clone(), idx);
        }
        let mut moves = Vec::with_capacity(names.len());
        for (idx, name) in names.iter().enumerate() {
            let spec = config.moves.get(name).unwrap().clone();
            let cancel_hit_indices = spec
                .cancel_on_hit
                .iter()
                .filter_map(|m| move_name_to_idx.get(m).copied())
                .collect();
            let cancel_block_indices = spec
                .cancel_on_block
                .iter()
                .filter_map(|m| move_name_to_idx.get(m).copied())
                .collect();
            let counter_followup_idx = spec
                .counter_followup
                .as_ref()
                .and_then(|m| move_name_to_idx.get(m).copied());
            moves.push(CompiledMove {
                id_num: idx as i32,
                spec,
                cancel_hit_indices,
                cancel_block_indices,
                counter_followup_idx,
            });
        }
        Self {
            roster_index,
            config,
            moves,
            move_name_to_idx,
        }
    }

    pub fn move_idx(&self, name: &str) -> Option<usize> {
        self.move_name_to_idx.get(name).copied()
    }
}

#[derive(Debug, Clone)]
pub struct GameDataBundle {
    pub rules: RulesConfig,
    pub map: MapConfig,
    pub maps: HashMap<String, MapConfig>,
    pub fighters: HashMap<String, CompiledFighter>,
}

impl GameDataBundle {
    pub fn load_from_dir(data_dir: &Path) -> Result<Self, String> {
        let rules_path = data_dir.join("rules").join("sports_v1.json");
        let maps_dir = data_dir.join("maps");
        let map_path = maps_dir.join("standard_arena.json");
        let rules_str = fs::read_to_string(&rules_path)
            .map_err(|e| format!("Failed to read rules {:?}: {}", rules_path, e))?;
        let map_str = fs::read_to_string(&map_path)
            .map_err(|e| format!("Failed to read map {:?}: {}", map_path, e))?;
        let rules: RulesConfig =
            serde_json::from_str(&rules_str).map_err(|e| format!("Invalid rules JSON: {}", e))?;
        let map: MapConfig =
            serde_json::from_str(&map_str).map_err(|e| format!("Invalid map JSON: {}", e))?;

        let mut maps = HashMap::new();
        maps.insert(map.map_id.clone(), map.clone());
        for dir in [maps_dir.clone(), maps_dir.join("hidden")] {
            if let Ok(entries) = fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|s| s.to_str()) == Some("json") && path.is_file() {
                        let s = fs::read_to_string(&path)
                            .map_err(|e| format!("Failed to read map {:?}: {}", path, e))?;
                        let cfg: MapConfig = serde_json::from_str(&s)
                            .map_err(|e| format!("Invalid map JSON {:?}: {}", path, e))?;
                        maps.insert(cfg.map_id.clone(), cfg);
                    }
                }
            }
        }

        let roster_order = ["ichigo", "naruto", "sasuke", "uryuu"];
        let mut fighters = HashMap::new();
        for (idx, fid) in roster_order.iter().enumerate() {
            let fpath = data_dir.join("fighters").join(format!("{}.json", fid));
            let fstr = fs::read_to_string(&fpath)
                .map_err(|e| format!("Failed to read fighter {:?}: {}", fpath, e))?;
            let fcfg: FighterConfig = serde_json::from_str(&fstr)
                .map_err(|e| format!("Invalid fighter JSON {}: {}", fid, e))?;
            fighters.insert(fid.to_string(), CompiledFighter::compile(idx, fcfg));
        }

        Ok(Self {
            rules,
            map,
            maps,
            fighters,
        })
    }

    pub fn resolve_map(&self, map_id: Option<&str>) -> Result<&MapConfig, String> {
        match map_id {
            None | Some("") => Ok(&self.map),
            Some(id) => self
                .maps
                .get(id)
                .ok_or_else(|| format!("Unknown map_id: {}", id)),
        }
    }
}
