use crate::config::GameDataBundle;
use crate::engine::MatchEngine;
use crate::state::{NUM_ACTIONS, OBS_DIM};
use rayon::prelude::*;

pub struct VecStepBatch {
    pub obs_p1: Vec<f32>, // len = num_envs * OBS_DIM
    pub obs_p2: Vec<f32>, // len = num_envs * OBS_DIM
    pub dones: Vec<bool>,
    pub winners: Vec<i8>,
    pub dmg_p1: Vec<f32>,
    pub dmg_p2: Vec<f32>,
}

pub struct VecMatchEngine {
    pub bundle: GameDataBundle,
    pub envs: Vec<MatchEngine>,
    pub auto_reset: bool,
    no_damage_frames: Vec<u32>,
    pub seed_counter: u64,
}

impl VecMatchEngine {
    pub fn new(
        bundle: GameDataBundle,
        matchups: &[(String, String)],
        base_seed: u64,
        obs_delay_override: Option<usize>,
        mirror_p2: bool,
        auto_reset: bool,
    ) -> Result<Self, String> {
        Self::new_with_maps(
            bundle,
            matchups,
            base_seed,
            obs_delay_override,
            mirror_p2,
            auto_reset,
            None,
        )
    }

    pub fn new_with_maps(
        bundle: GameDataBundle,
        matchups: &[(String, String)],
        base_seed: u64,
        obs_delay_override: Option<usize>,
        mirror_p2: bool,
        auto_reset: bool,
        map_ids: Option<&[String]>,
    ) -> Result<Self, String> {
        let mut envs = Vec::with_capacity(matchups.len());
        for (idx, (p1, p2)) in matchups.iter().enumerate() {
            let mid = map_ids
                .filter(|v| !v.is_empty())
                .map(|v| v[idx % v.len()].as_str());
            let eng = MatchEngine::new_with_map(
                &bundle,
                p1,
                p2,
                base_seed + idx as u64,
                obs_delay_override,
                mirror_p2,
                false,
                mid,
            )?;
            envs.push(eng);
        }
        Ok(Self {
            bundle,
            envs,
            auto_reset,
            no_damage_frames: vec![0; matchups.len()],
            seed_counter: base_seed + matchups.len() as u64,
        })
    }

    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    pub fn reset_all(&mut self, base_seed: u64) -> (Vec<f32>, Vec<f32>) {
        let n = self.envs.len();
        self.no_damage_frames.fill(0);
        self.seed_counter = base_seed + n as u64;
        let results: Vec<_> = self
            .envs
            .par_iter_mut()
            .enumerate()
            .map(|(i, env)| env.reset(base_seed + i as u64))
            .collect();
        let mut o1 = Vec::with_capacity(n * OBS_DIM);
        let mut o2 = Vec::with_capacity(n * OBS_DIM);
        for (a, b) in results {
            o1.extend_from_slice(&a);
            o2.extend_from_slice(&b);
        }
        (o1, o2)
    }

    pub fn current_action_masks_all(&self) -> (Vec<bool>, Vec<bool>) {
        let n = self.envs.len();
        let mut m1 = Vec::with_capacity(n * NUM_ACTIONS);
        let mut m2 = Vec::with_capacity(n * NUM_ACTIONS);
        for env in &self.envs {
            let (a, b) = env.current_action_masks();
            m1.extend_from_slice(&a);
            m2.extend_from_slice(&b);
        }
        (m1, m2)
    }

    pub fn step_batch(&mut self, actions_p1: &[u8], actions_p2: &[u8]) -> Result<VecStepBatch, String> {
        let n = self.envs.len();
        if actions_p1.len() != n || actions_p2.len() != n {
            return Err(format!(
                "Action batch length mismatch: expected {}, got ({}, {})",
                n,
                actions_p1.len(),
                actions_p2.len()
            ));
        }
        let auto_reset = self.auto_reset;
        let base_seed = self.seed_counter;
        self.seed_counter += n as u64;

        let results: Vec<_> = self
            .envs
            .par_iter_mut()
            .zip(self.no_damage_frames.par_iter_mut())
            .enumerate()
            .map(|(i, (env, idle))| {
                let mut res = env.step(actions_p1[i], actions_p2[i]);
                let limit = env.rules.stall_watchdog_frames;
                if !res.done && limit > 0 {
                    *idle = if res.damage_dealt_p1 > 0.0 || res.damage_dealt_p2 > 0.0 {
                        0
                    } else {
                        *idle + 1
                    };
                    if *idle >= limit {
                        env.done = true;
                        env.winner = 0;
                        res.winner = 0;
                        env.finish_reason = "technical_abort_no_damage".into();
                        res.done = true;
                    }
                }
                if res.done && auto_reset {
                    *idle = 0;
                    let (new_o1, new_o2) = env.reset(base_seed + i as u64);
                    res.obs_p1 = new_o1;
                    res.obs_p2 = new_o2;
                }
                res
            })
            .collect();

        let mut obs_p1 = Vec::with_capacity(n * OBS_DIM);
        let mut obs_p2 = Vec::with_capacity(n * OBS_DIM);
        let mut dones = Vec::with_capacity(n);
        let mut winners = Vec::with_capacity(n);
        let mut dmg_p1 = Vec::with_capacity(n);
        let mut dmg_p2 = Vec::with_capacity(n);

        for r in results {
            obs_p1.extend_from_slice(&r.obs_p1);
            obs_p2.extend_from_slice(&r.obs_p2);
            dones.push(r.done);
            winners.push(r.winner);
            dmg_p1.push(r.damage_dealt_p1);
            dmg_p2.push(r.damage_dealt_p2);
        }

        Ok(VecStepBatch {
            obs_p1,
            obs_p2,
            dones,
            winners,
            dmg_p1,
            dmg_p2,
        })
    }
}
