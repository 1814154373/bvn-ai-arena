use _bvn_core::config::GameDataBundle;
use _bvn_core::engine::MatchEngine;
use _bvn_core::state::Action;
use std::path::PathBuf;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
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
