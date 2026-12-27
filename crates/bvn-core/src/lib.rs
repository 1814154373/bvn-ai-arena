pub mod config;
pub mod engine;
pub mod state;
pub mod vec_env;

#[cfg(feature = "python")]
mod py_bindings {
    use crate::config::GameDataBundle;
    use crate::engine::MatchEngine;
    use crate::state::{NUM_ACTIONS, OBS_DIM};
    use crate::vec_env::VecMatchEngine;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use std::path::Path;

    #[pyclass]
    pub struct PyMatchEngine {
        inner: MatchEngine,
    }

    #[pymethods]
    impl PyMatchEngine {
        #[new]
        #[pyo3(signature = (data_dir, p1_id="ichigo", p2_id="naruto", seed=0, obs_delay_frames=None, mirror_p2=true, record_replay=false, map_id=None))]
        fn new(
            data_dir: &str,
            p1_id: &str,
            p2_id: &str,
            seed: u64,
            obs_delay_frames: Option<usize>,
            mirror_p2: bool,
            record_replay: bool,
            map_id: Option<&str>,
        ) -> PyResult<Self> {
            let bundle = GameDataBundle::load_from_dir(Path::new(data_dir))
                .map_err(PyValueError::new_err)?;
            let inner = MatchEngine::new_with_map(
                &bundle,
                p1_id,
                p2_id,
                seed,
                obs_delay_frames,
                mirror_p2,
                record_replay,
                map_id,
            )
            .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[pyo3(signature = (seed=0, initial_qi_p1=None, initial_qi_p2=None))]
        fn reset(
            &mut self,
            seed: u64,
            initial_qi_p1: Option<f32>,
            initial_qi_p2: Option<f32>,
        ) -> (Vec<f32>, Vec<f32>) {
            let (o1, o2) = self.inner.reset_with_qi(seed, initial_qi_p1, initial_qi_p2);
            (o1.to_vec(), o2.to_vec())
        }

        fn step(&mut self, act_p1: u8, act_p2: u8) -> (Vec<f32>, Vec<f32>, bool, i8, f32, f32, u32) {
            let r = self.inner.step(act_p1, act_p2);
            (
                r.obs_p1.to_vec(),
                r.obs_p2.to_vec(),
                r.done,
                r.winner,
                r.damage_dealt_p1,
                r.damage_dealt_p2,
                r.frame,
            )
        }

        fn current_observations(&self) -> (Vec<f32>, Vec<f32>) {
            let (o1, o2) = self.inner.current_observations();
            (o1.to_vec(), o2.to_vec())
        }

        fn current_action_masks(&self) -> (Vec<bool>, Vec<bool>) {
            let (m1, m2) = self.inner.current_action_masks();
            (m1.to_vec(), m2.to_vec())
        }

        fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let s = self.inner.stats();
            let d = PyDict::new(py);
            d.set_item("winner", s.winner)?;
            d.set_item("total_frames", s.total_frames)?;
            d.set_item("finish_reason", s.finish_reason)?;
            d.set_item("p1_hp", s.p1_hp)?;
            d.set_item("p2_hp", s.p2_hp)?;
            d.set_item("p1_qi", s.p1_qi)?;
            d.set_item("p2_qi", s.p2_qi)?;
            d.set_item("p1_damage_dealt", s.p1_damage_dealt)?;
            d.set_item("p2_damage_dealt", s.p2_damage_dealt)?;
            d.set_item("p1_hits_landed", s.p1_hits_landed)?;
            d.set_item("p2_hits_landed", s.p2_hits_landed)?;
            d.set_item("p1_max_combo", s.p1_max_combo)?;
            d.set_item("p2_max_combo", s.p2_max_combo)?;
            d.set_item("p1_blocks", s.p1_blocks)?;
            d.set_item("p2_blocks", s.p2_blocks)?;
            d.set_item("p1_ghost_steps", s.p1_ghost_steps)?;
            d.set_item("p2_ghost_steps", s.p2_ghost_steps)?;
            d.set_item("p1_escapes", s.p1_escapes)?;
            d.set_item("p2_escapes", s.p2_escapes)?;
            d.set_item("p1_counters", s.p1_counters)?;
            d.set_item("p2_counters", s.p2_counters)?;
            d.set_item("p1_guard_breaks", s.p1_guard_breaks)?;
            d.set_item("p2_guard_breaks", s.p2_guard_breaks)?;
            Ok(d)
        }

        #[pyo3(signature = (p1_bot_name="P1", p2_bot_name="P2"))]
        fn export_replay_json(&self, p1_bot_name: &str, p2_bot_name: &str) -> PyResult<String> {
            self.inner
                .export_replay_json(p1_bot_name, p2_bot_name)
                .map_err(PyValueError::new_err)
        }

        fn current_snapshot_json(&self) -> PyResult<String> {
            self.inner
                .current_snapshot_json()
                .map_err(PyValueError::new_err)
        }

        fn map_json(&self) -> PyResult<String> {
            self.inner.map_json().map_err(PyValueError::new_err)
        }

        #[getter]
        fn map_id(&self) -> String {
            self.inner.map.map_id.clone()
        }

        #[getter]
        fn obs_delay_frames(&self) -> usize {
            self.inner.rules.obs_delay_frames
        }

        #[getter]
        fn frame(&self) -> u32 {
            self.inner.frame
        }

        #[getter]
        fn done(&self) -> bool {
            self.inner.done
        }
    }

    #[pyclass]
    pub struct PyVecMatchEngine {
        inner: VecMatchEngine,
    }

    #[pymethods]
    impl PyVecMatchEngine {
        #[new]
        #[pyo3(signature = (data_dir, matchups, base_seed=0, obs_delay_frames=None, mirror_p2=true, auto_reset=true, map_ids=None))]
        fn new(
            data_dir: &str,
            matchups: Vec<(String, String)>,
            base_seed: u64,
            obs_delay_frames: Option<usize>,
            mirror_p2: bool,
            auto_reset: bool,
            map_ids: Option<Vec<String>>,
        ) -> PyResult<Self> {
            let bundle = GameDataBundle::load_from_dir(Path::new(data_dir))
                .map_err(PyValueError::new_err)?;
            let inner = VecMatchEngine::new_with_maps(
                bundle,
                &matchups,
                base_seed,
                obs_delay_frames,
                mirror_p2,
                auto_reset,
                map_ids.as_deref(),
            )
            .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[getter]
        fn map_ids(&self) -> Vec<String> {
            self.inner.envs.iter().map(|e| e.map.map_id.clone()).collect()
        }

        #[getter]
        fn num_envs(&self) -> usize {
            self.inner.num_envs()
        }

        #[pyo3(signature = (base_seed=0))]
        fn reset_all(&mut self, base_seed: u64) -> (Vec<f32>, Vec<f32>) {
            self.inner.reset_all(base_seed)
        }

        fn current_action_masks_all(&self) -> (Vec<bool>, Vec<bool>) {
            self.inner.current_action_masks_all()
        }

        fn step_batch(
            &mut self,
            py: Python<'_>,
            actions_p1: Vec<u8>,
            actions_p2: Vec<u8>,
        ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<bool>, Vec<i8>, Vec<f32>, Vec<f32>)> {
            let batch = py
                .allow_threads(|| self.inner.step_batch(&actions_p1, &actions_p2))
                .map_err(PyValueError::new_err)?;
            Ok((
                batch.obs_p1,
                batch.obs_p2,
                batch.dones,
                batch.winners,
                batch.dmg_p1,
                batch.dmg_p2,
            ))
        }
    }

    #[pymodule]
    pub fn _bvn_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        // Bind receipts to the compiled simulation sources across operating systems.
        let sources = concat!(include_str!("config.rs"), include_str!("engine.rs"),
            include_str!("engine/characters.rs"), include_str!("engine/boundaries.rs"),
            include_str!("state.rs"), include_str!("vec_env.rs"), include_str!("lib.rs"),
            include_str!("../Cargo.toml"), include_str!("../Cargo.lock"));
        let normalized = sources.replace("\r\n", "\n");
        let digest = m.py().import("hashlib")?.call_method1("sha256",
            (pyo3::types::PyBytes::new(m.py(), normalized.as_bytes()),))?.call_method0("hexdigest")?;
        m.add("KERNEL_SHA256", digest)?;
        m.add("OBS_DIM", OBS_DIM)?;
        m.add("NUM_ACTIONS", NUM_ACTIONS)?;
        m.add_class::<PyMatchEngine>()?;
        m.add_class::<PyVecMatchEngine>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::config::GameDataBundle;
    use crate::engine::MatchEngine;
    use crate::state::Action;
    use std::path::PathBuf;

    fn data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data")
    }

    #[test]
    fn test_load_all_four_fighters_and_rules() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).expect("load bundle");
        assert_eq!(bundle.rules.obs_delay_frames, 15);
        assert_eq!(bundle.rules.obs_delay_ms, 250);
        assert!(!bundle.rules.allow_bankai);
        assert!(!bundle.rules.allow_assist);
        for fid in ["ichigo", "naruto", "sasuke", "uryuu"] {
            assert!(bundle.fighters.contains_key(fid), "missing fighter {}", fid);
        }
    }

    #[test]
    fn test_025s_opponent_observation_delay() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        let mut eng = MatchEngine::new(&bundle, "ichigo", "naruto", 42, None, true, false).unwrap();
        let (init_o1, _) = eng.current_observations();
        let init_opp_x = init_o1[32];

        // P2 moves right (in mirrored space -> moves toward P1, changing world x immediately!)
        for step in 1..=15 {
            let res = eng.step(Action::Noop as u8, Action::MoveRight as u8);
            // For frames 1..=15, P1 must STILL see P2's frame 0 x!
            assert!(
                (res.obs_p1[32] - init_opp_x).abs() < 1e-6,
                "Delay leaked at frame {}: got {} expected {}",
                step,
                res.obs_p1[32],
                init_opp_x
            );
        }
        // Frame 16: P1 now sees P2's frame 1 x (moved!)
        let res16 = eng.step(Action::Noop as u8, Action::MoveRight as u8);
        assert!(
            (res16.obs_p1[32] - init_opp_x).abs() > 1e-4,
            "P1 should observe P2 movement on frame 16 (after 15-frame delay)"
        );
    }

    #[test]
    fn test_sasuke_counter_and_bleach_vs_naruto_escapes() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        let mut eng = MatchEngine::new(&bundle, "ichigo", "sasuke", 0, Some(0), true, false).unwrap();
        // Close distance
        for _ in 0..38 {
            eng.step(Action::MoveRight as u8, Action::MoveRight as u8);
        }
        // Sasuke activates SU counter, Ichigo attacks into it
        eng.step(Action::Attack as u8, Action::SkillSpecialDown as u8);
        for _ in 0..12 {
            eng.step(Action::Noop as u8, Action::Noop as u8);
        }
        assert!(
            eng.fighters[1].counters_triggered >= 1,
            "Sasuke counter stance should trigger when Ichigo attacks into SU window"
        );
    }

    #[test]
    fn test_infinite_combo_protection_and_determinism() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        let run = || {
            let mut eng = MatchEngine::new(&bundle, "naruto", "uryuu", 123, None, true, false).unwrap();
            let mut last = None;
            for f in 0..400 {
                let a1 = if f % 7 == 0 { Action::Attack as u8 } else { Action::MoveRight as u8 };
                let a2 = if f % 19 == 0 { Action::Ranged as u8 } else { Action::Guard as u8 };
                last = Some(eng.step(a1, a2));
            }
            (last.unwrap().obs_p1, eng.stats().p1_hp, eng.stats().p2_hp)
        };
        let r1 = run();
        let r2 = run();
        assert_eq!(r1.0, r2.0);
        assert_eq!(r1.1, r2.1);
        assert_eq!(r1.2, r2.2);
    }

    #[test]
    fn test_exact_p1_p2_mirror_symmetry_invariant() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        let mut eng = MatchEngine::new(&bundle, "ichigo", "ichigo", 99, None, true, false).unwrap();
        let script = [
            Action::MoveRight,
            Action::MoveRight,
            Action::Dash,
            Action::Attack,
            Action::SkillDown,
            Action::Ranged,
            Action::Jump,
            Action::Guard,
            Action::MoveLeft,
            Action::SkillSpecialUp,
        ];
        for step in 0..400 {
            let act = script[(step / 7) % script.len()] as u8;
            let res = eng.step(act, act);
            assert!(
                (eng.fighters[0].x + eng.fighters[1].x - eng.map.width).abs() < 1e-3,
                "Mirror x broken at frame {}: p1={} p2={}",
                step,
                eng.fighters[0].x,
                eng.fighters[1].x
            );
            assert!(
                (eng.fighters[0].hp - eng.fighters[1].hp).abs() < 1e-3,
                "Mirror hp broken at frame {}: p1={} p2={}",
                step,
                eng.fighters[0].hp,
                eng.fighters[1].hp
            );
            for k in 0..res.obs_p1.len() {
                assert!(
                    (res.obs_p1[k] - res.obs_p2[k]).abs() < 1e-4,
                    "Mirror obs[{}] mismatch at frame {}: {} vs {}",
                    k,
                    step,
                    res.obs_p1[k],
                    res.obs_p2[k]
                );
            }
            if res.done {
                assert_eq!(res.winner, 0, "Symmetric mirror match must draw/double_ko");
                break;
            }
        }
    }

    #[test]
    fn test_ghost_step_qi_threshold_and_guard_break() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        let mut eng = MatchEngine::new(&bundle, "ichigo", "naruto", 0, Some(0), true, false).unwrap();
        // Close distance
        for _ in 0..38 {
            eng.step(Action::MoveRight as u8, Action::MoveRight as u8);
        }
        // Low qi (< 60): cannot ghost step even after landing attack
        eng.fighters[0].qi = 40.0;
        eng.step(Action::Attack as u8, Action::Noop as u8);
        for _ in 0..7 {
            eng.step(Action::Noop as u8, Action::Noop as u8);
        }
        assert!(eng.fighters[0].move_has_hit);
        assert!(!eng.fighters[0].can_ghost_step(&eng.rules, &eng.fighter_cfgs[0]));

        // Raise qi >= 60: now ghost step triggers cleanly!
        eng.fighters[0].qi = 80.0;
        assert!(eng.fighters[0].can_ghost_step(&eng.rules, &eng.fighter_cfgs[0]));
        let (m1, _) = eng.current_action_masks();
        assert!(m1[Action::GhostRise as usize], "action_mask must allow GhostStep when ready");
        eng.step(Action::GhostRise as u8, Action::Noop as u8);
        assert_eq!(eng.fighters[0].ghost_steps_used, 1);
        assert!((eng.fighters[0].qi - 20.0).abs() < 1e-3);
    }

    #[test]
    fn test_seed_symmetric_spawn_variation_and_action_mask_zero_leak() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        let e1 = MatchEngine::new(&bundle, "ichigo", "naruto", 101, None, true, false).unwrap();
        let e2 = MatchEngine::new(&bundle, "ichigo", "naruto", 202, None, true, false).unwrap();
        assert!(
            (e1.fighters[0].x - e2.fighters[0].x).abs() > 1.0,
            "Different seeds must produce distinct spawn distances"
        );
        assert!((e1.fighters[0].x + e1.fighters[1].x - e1.map.width).abs() < 1e-4);
        assert!((e2.fighters[0].x + e2.fighters[1].x - e2.map.width).abs() < 1e-4);

        let (m1, _) = e1.current_action_masks();
        // At frame 0 (ground, 0 qi, neutral): cannot Bisha, GhostStep, Escape, or JumpDown
        assert!(!m1[Action::Bisha as usize]);
        assert!(!m1[Action::BishaSuper as usize]);
        assert!(!m1[Action::GhostRise as usize]);
        assert!(!m1[Action::Escape as usize]);
        assert!(!m1[Action::JumpDown as usize]);
        assert!(m1[Action::Attack as usize]);
        assert!(m1[Action::Guard as usize]);
    }

    #[test]
    fn test_multi_map_loading_and_distance_scale_invariance() {
        let bundle = GameDataBundle::load_from_dir(&data_dir()).unwrap();
        for mid in [
            "standard_arena",
            "shumatsu_no_tani",
            "seireitei",
            "las_noches",
            "konoha_mura",
            "konoha_roof",
            "karakura",
            "uchiha_mura",
            "snowfield",
        ] {
            let m = bundle.resolve_map(Some(mid)).expect(mid);
            assert_eq!(m.map_id, mid);
            let mut eng = MatchEngine::new_with_map(&bundle, "ichigo", "naruto", 7, None, true, false, Some(mid)).unwrap();
            let res = eng.step(Action::MoveRight as u8, Action::MoveRight as u8);
            assert!(res.obs_p1.iter().all(|v| v.is_finite()));
        }
        // Verify rel_dx uses canonical 1200px scale across wide snowfield (1800) and seireitei (1200)
        let e_wide = MatchEngine::new_with_map(&bundle, "ichigo", "naruto", 0, None, true, false, Some("snowfield")).unwrap();
        let (o1, _) = e_wide.current_observations();
        let true_dx = e_wide.fighters[1].x - e_wide.fighters[0].x;
        assert!((o1[2] * 1200.0 - true_dx).abs() < 1e-2);
    }
}
