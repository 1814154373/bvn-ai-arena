"""Comprehensive unit & integration tests for BVN AI Arena v2.5 upgrades:
- 8 original BVN maps (2 public + 6 hidden blind-competition maps) & fingerprint isolation
- Width-invariant obs[2] (rel_dx) across variable-width stages (1160px..1800px)
- BT-Elo with fixed anchor, stratified block-bootstrap 95% CI, statistical tie groups
- Bot subset filtering (rescore --exclude/--only + live Dashboard query filtering)
- 4x4 fighter matchup heatmap & 5-axis AI tactical profiles
- Parallel TournamentRunner (--workers 2), compact action-stream replays + expand/verify
- Streaming checkpoint.jsonl + resume=True & incremental merge_from
- Dashboard 3-tier benchmarks, /api/maps, and real-time Play vs AI (/api/play/{start,ready,step,stop})
- Training evolution snapshots (SnapshotManager) & read-only host clock (clock.py)
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from bvn_arena import (
    ALL_MAPS,
    DEFAULT_MAP_ID,
    HIDDEN_MAPS,
    OBS_DIM,
    PUBLIC_MAPS,
    BvnDualEnv,
    BvnSingleAgentEnv,
    BvnVecEnv,
    TournamentRunner,
    compute_4x4_fighter_matrix,
    compute_bt_with_ci,
    compute_ruleset_fingerprint,
    compute_tactical_profiles,
    default_data_dir,
    expand_replay,
    list_available_maps,
    play_match,
    rescore_tournament_payload,
    resolve_map_pool,
    verify_replay,
)
from bvn_arena.dashboard_server import ArenaHubService, make_handler


# ==================== 1. MULTI-MAP ENGINE & FINGERPRINT ISOLATION ====================

def test_all_8_original_maps_load_and_preserve_obs_dim() -> None:
    assert PUBLIC_MAPS == ("shumatsu_no_tani", "seireitei")
    assert len(HIDDEN_MAPS) == 6
    assert len(ALL_MAPS) == 8
    assert resolve_map_pool("public") == PUBLIC_MAPS
    assert resolve_map_pool("hidden") == HIDDEN_MAPS
    assert resolve_map_pool("all") == ALL_MAPS
    assert resolve_map_pool("seireitei,snowfield") == ("seireitei", "snowfield")

    catalog = list_available_maps(include_hidden=True)
    catalog_ids = {m["map_id"] for m in catalog}
    assert set(ALL_MAPS).issubset(catalog_ids)
    assert DEFAULT_MAP_ID in catalog_ids

    # Every single map must step cleanly in BvnDualEnv and maintain OBS_DIM=84
    for mid in ALL_MAPS:
        env = BvnDualEnv("ichigo", "naruto", map_id=mid, record_replay=True)
        o1, o2 = env.reset(seed=7)
        assert o1.shape == (OBS_DIM,) and o2.shape == (OBS_DIM,)
        m_meta = json.loads(env.map_json())
        assert m_meta["map_id"] == mid
        assert m_meta["width"] >= 1160.0
        for _ in range(15):
            o1, o2, _, _, done, _ = env.step(2, 1)
            if done:
                break
        snap = json.loads(env.current_snapshot_json())
        assert "fighters" in snap and len(snap["fighters"]) == 2


def test_hidden_maps_excluded_from_ruleset_fingerprint(tmp_path: Path) -> None:
    """Revealing or modifying hidden competition maps must NOT invalidate training receipts."""
    src_data = default_data_dir()
    dst_data = tmp_path / "data"
    shutil.copytree(src_data, dst_data)
    fp_before = compute_ruleset_fingerprint(dst_data)

    # Modify a hidden map and add a new hidden map
    hidden_snow = dst_data / "maps" / "hidden" / "snowfield.json"
    snow_data = json.loads(hidden_snow.read_text(encoding="utf-8"))
    snow_data["width"] = 1900.0
    hidden_snow.write_text(json.dumps(snow_data), encoding="utf-8")
    (dst_data / "maps" / "hidden" / "secret_new_map.json").write_text(
        json.dumps(snow_data), encoding="utf-8"
    )
    assert compute_ruleset_fingerprint(dst_data) == fp_before

    # Modifying a PUBLIC map MUST change the ruleset fingerprint
    pub_map = dst_data / "maps" / "seireitei.json"
    seirei = json.loads(pub_map.read_text(encoding="utf-8"))
    seirei["width"] = 1250.0
    pub_map.write_text(json.dumps(seirei), encoding="utf-8")
    assert compute_ruleset_fingerprint(dst_data) != fp_before


def test_vec_env_multi_map_cycling() -> None:
    vec = BvnVecEnv(num_envs=4, map_ids=PUBLIC_MAPS, base_seed=123)
    assert vec.map_ids == ["shumatsu_no_tani", "seireitei", "shumatsu_no_tani", "seireitei"]
    o1, o2 = vec.reset_all(base_seed=123)
    assert o1.shape == (4, OBS_DIM) and o2.shape == (4, OBS_DIM)
    actions = np.zeros(4, dtype=np.int32)
    no1, no2, done, winners, dmg1, dmg2 = vec.step_batch(actions, actions)
    assert no1.shape == (4, OBS_DIM) and no2.shape == (4, OBS_DIM)
    assert done.shape == (4,) and winners.shape == (4,) and dmg1.shape == (4,) and dmg2.shape == (4,)

    single = BvnSingleAgentEnv(fighter_id="ichigo", map_id="shumatsu_no_tani")
    assert single.opponent.name == "COM_VeryHard"
    o, _ = single.reset(seed=9)
    assert o.shape == (OBS_DIM,)
    o2, _, _, _, _ = single.step(7)
    assert o2.shape == (OBS_DIM,)


# ==================== 2. BT-ELO 95% CI, ANCHOR, TIE GROUPS & RESCORING ====================

def test_bt_ci_fixed_anchor_and_statistical_ties() -> None:
    # Construct synthetic series with clear winner A > B == C > D
    rows = []
    for s in range(1, 21):
        # A dominates B, C, D
        rows.append({"stratum": ("m1", s), "a": "A", "b": "B", "score": 0.9 if s % 5 else 0.0})
        rows.append({"stratum": ("m1", s), "a": "A", "b": "C", "score": 0.9 if s % 5 else 0.0})
        rows.append({"stratum": ("m1", s), "a": "A", "b": "D", "score": 1.0})
        # B and C split 50/50
        rows.append({"stratum": ("m1", s), "a": "B", "b": "C", "score": 1.0 if s % 2 == 0 else 0.0})
        # B and C beat D strongly
        rows.append({"stratum": ("m1", s), "a": "B", "b": "D", "score": 1.0 if s % 6 else 0.0})
        rows.append({"stratum": ("m1", s), "a": "C", "b": "D", "score": 1.0 if s % 6 else 0.0})

    out = compute_bt_with_ci(rows, ["A", "B", "C", "D"], anchor="D", base_elo=0.0, bootstrap=200, seed=42)
    assert out["anchor"] == "D"
    assert out["ratings"]["D"]["rating"] == 0.0
    assert out["ratings"]["D"]["low"] == 0.0 and out["ratings"]["D"]["high"] == 0.0
    assert out["ratings"]["A"]["rating"] > out["ratings"]["B"]["rating"] > 0.0
    # B and C are statistically tied -> same stat_rank!
    assert out["stat_rank"]["B"] == out["stat_rank"]["C"]
    # A is clearly ahead of D (CI strictly positive)
    assert out["ratings"]["A"]["low"] > 0.0


def test_rescore_subset_filtering_and_diagnostics(tmp_path: Path) -> None:
    out_dir = tmp_path / "cup_filter"
    res = TournamentRunner(
        bots=["builtin:VERY_HARD", "builtin:HELL", "builtin:L1_SPAM_ATTACK"],
        fighters=("ichigo", "naruto"),
        maps=("shumatsu_no_tani",),
        seeds_per_pair=1,
        isolated=False,
        output_dir=out_dir,
        replay_mode="none",
        bootstrap=100,
    ).run()
    assert len(res["leaderboard"]) == 3
    rescored = rescore_tournament_payload(res, bootstrap=100)
    assert [(r["bot"], r["bt_elo"]) for r in rescored["leaderboard"]] == [
        (r["bot"], r["bt_elo"]) for r in res["leaderboard"]
    ]
    assert "fighter_matchup_matrix" in res
    assert "tactical_profiles" in res

    # Exclude L1_SpamAttack and anchor COM_VeryHard = 0
    sub = rescore_tournament_payload(
        res,
        exclude_bots=["L1_SpamAttack"],
        anchor="COM_VeryHard",
        bootstrap=100,
    )
    assert [r["bot"] for r in sub["leaderboard"]] in (
        ["COM_Hell", "COM_VeryHard"],
        ["COM_VeryHard", "COM_Hell"],
    )
    assert sub["filter_meta"]["excluded_bots"] == ["L1_SpamAttack"]
    assert sub["filter_meta"]["anchor"] == "COM_VeryHard"
    assert sub["filter_meta"]["filtered"] is True
    vh_row = next(r for r in sub["leaderboard"] if r["bot"] == "COM_VeryHard")
    assert vh_row["bt_elo"] == 0.0
    assert vh_row["elo"] == 0.0
    assert len(sub["entrants"]) == 2
    assert sum(vh_row[k] for k in ("round_wins", "round_losses", "round_draws", "unresolved_rounds")) == len(sub["matches"])
    # All retained series/matches must involve only the 2 included bots
    assert all(
        s["p1_bot"] != "L1_SpamAttack" and s["p2_bot"] != "L1_SpamAttack"
        for s in sub["series"]
    )
    assert all(
        m["p1_bot"] != "L1_SpamAttack" and m["p2_bot"] != "L1_SpamAttack"
        for m in sub["matches"]
    )

    # 4x4 matrix & tactical profiles sanity
    fmat = compute_4x4_fighter_matrix(sub["matches"], fighters=("ichigo", "naruto"))
    assert "ichigo" in fmat and "naruto" in fmat["ichigo"]
    assert fmat["ichigo"]["naruto"]["games"] > 0
    tprof = compute_tactical_profiles(sub["matches"], ["COM_VeryHard", "COM_Hell"])
    assert set(tprof.keys()) == {"COM_VeryHard", "COM_Hell"}
    for prof in tprof.values():
        assert {
            "avg_damage",
            "avg_combo",
            "blocks_per_round",
            "ghost_per_round",
            "escapes_per_round",
            "norm_offense",
            "norm_defense",
        }.issubset(prof.keys())


# ==================== 3. COMPACT REPLAYS, PARALLEL WORKERS, RESUME & MERGE ====================

def test_compact_replay_expand_and_verify(tmp_path: Path) -> None:
    full_path = tmp_path / "full.replay.json.gz"
    compact_path = tmp_path / "compact.replay.json.gz"
    play_match(
        "builtin:VERY_HARD",
        "builtin:HELL",
        "ichigo",
        "sasuke",
        seed=77,
        initial_qi_p1=99.997, initial_qi_p2=300.0,
        isolated=False,
        replay_output_path=full_path,
        map_id="seireitei",
        replay_mode="full",
    )
    play_match(
        "builtin:VERY_HARD",
        "builtin:HELL",
        "ichigo",
        "sasuke",
        seed=77,
        initial_qi_p1=99.997, initial_qi_p2=300.0,
        isolated=False,
        replay_output_path=compact_path,
        map_id="seireitei",
        replay_mode="compact",
    )
    # Compact replay must be significantly smaller than full frame-by-frame replay
    assert compact_path.stat().st_size * 5 < full_path.stat().st_size
    compact_obj = json.loads(gzip.decompress(compact_path.read_bytes()).decode("utf-8"))
    assert compact_obj["format_version"] == "bvn_replay_compact_v1"
    assert "frames" not in compact_obj and len(compact_obj["actions"]) > 10

    # verify_replay works identically on both full and compact replays
    v_full = verify_replay(full_path)
    v_compact = verify_replay(compact_path)
    assert v_full["format"] == "full" and v_compact["format"] == "compact"
    assert v_full["winner"] == v_compact["winner"]
    assert v_full["frames"] == v_compact["frames"]
    assert v_compact["map_id"] == "seireitei"

    # expand_replay reconstructs exact frame stream & stats
    expanded = expand_replay(compact_obj)
    full_obj = json.loads(gzip.decompress(full_path.read_bytes()).decode("utf-8"))
    assert expanded["format_version"] == "bvn_replay_v1"
    assert expanded["frames"] == full_obj["frames"]
    assert 99.99 < expanded["frames"][0]["fighters"][0]["qi"] < 100
    assert expanded["stats"]["winner"] == full_obj["stats"]["winner"]
    assert expanded["map"]["map_id"] == "seireitei"


def test_parallel_workers_checkpoint_resume_and_incremental_merge(tmp_path: Path) -> None:
    cup_a = tmp_path / "cup_a"
    # 1. Run parallel workers=2 with compact replays across 2 public maps
    res_a = TournamentRunner(
        bots=["builtin:VERY_HARD", "builtin:HELL"],
        fighters=("ichigo",),
        maps="public",
        seeds_per_pair=1,
        isolated=False,
        output_dir=cup_a,
        workers=2,
        replay_mode="compact",
        bootstrap=80,
    ).run()
    assert res_a["status"] == "finished"
    assert res_a["total_series"] == 4  # 1x1x2 swap x 2 maps
    assert sorted(res_a["maps"]) == sorted(PUBLIC_MAPS)
    assert (cup_a / "checkpoint.jsonl").is_file()
    assert (cup_a / "matches.jsonl.gz").is_file()
    # Verify a compact replay saved by worker pool
    first_rp = cup_a / res_a["matches"][0]["replay_path"]
    v_worker = verify_replay(first_rp)
    assert v_worker["format"] == "compact" and v_worker["frames"] > 0

    # 2. Resume the completed tournament -> skips all already-completed fixtures!
    checkpoint = cup_a / "checkpoint.jsonl"
    complete = checkpoint.read_bytes()
    with checkpoint.open("ab") as stream:
        stream.write(b'{"fixture_key":')
    res_resume = TournamentRunner(
        bots=["builtin:VERY_HARD", "builtin:HELL"],
        fighters=("ichigo",),
        maps="public",
        seeds_per_pair=1,
        isolated=False,
        output_dir=cup_a,
        workers=2,
        replay_mode="compact",
        resume=True,
        bootstrap=80,
    ).run()
    assert res_resume["total_series"] == res_a["total_series"]
    assert res_resume["series"] == res_a["series"]
    assert res_resume["matches"] == res_a["matches"]
    assert checkpoint.read_bytes() == complete
    options = dict(bots=["builtin:VERY_HARD", "builtin:HELL"], fighters=("ichigo",),
                   isolated=False, output_dir=cup_a, replay_mode="compact", resume=True)
    with pytest.raises(ValueError, match="configuration"):
        TournamentRunner(**options, maps="hidden").run()
    checkpoint.write_bytes(complete + b'{}\n')
    with pytest.raises(ValueError, match="Invalid checkpoint line"):
        TournamentRunner(**options, maps="public").run()
    checkpoint.write_bytes(complete)

    # 3. Incremental merge: add a 3rd bot (L1_SpamAttack) without replaying VH vs HELL!
    cup_merged = tmp_path / "cup_merged"
    res_m = TournamentRunner(
        bots=["builtin:VERY_HARD", "builtin:HELL", "builtin:L1_SPAM_ATTACK"],
        fighters=("ichigo",),
        maps="public",
        seeds_per_pair=1,
        isolated=False,
        output_dir=cup_merged,
        merge_from=cup_a,
        workers=2,
        replay_mode="compact",
        bootstrap=80,
    ).run()
    assert res_m["total_series"] == 12  # 3 pairs x 2 swap x 2 maps
    batches = {s["run_batch"] for s in res_m["series"]}
    assert batches == {1, 2}
    # The original VH vs HELL series stayed in batch 1!
    vh_hell_batches = {
        s["run_batch"]
        for s in res_m["series"]
        if {s["p1_bot"], s["p2_bot"]} == {"COM_VeryHard", "COM_Hell"}
    }
    assert vh_hell_batches == {1}


# ==================== 4. DASHBOARD API: MAPS, LIVE FILTERING & PLAY VS AI ====================

@pytest.mark.parametrize("direction,event", [(17,"p1_ghost_rise"), (19,"p1_ghost_ground_lunge")])
def test_live_ghost_chord_and_meter(tmp_path, direction, event, monkeypatch):
    # Warmup timing is covered separately; this test exercises a fighting sequence.
    monkeypatch.setattr("bvn_arena.dashboard_server.LIVE_READY_COUNTDOWN_MS", 0)
    shutil.copytree(default_data_dir(), tmp_path / "data")
    for rel, changes in [
        ("maps/standard_arena.json", {"spawn_p1_x":577, "spawn_p2_x":623}),
        ("rules/sports_v1.json", {"spawn_jitter_x":0}),
    ]:
        path = tmp_path / "data" / rel
        path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | changes), "utf-8")
    service = ArenaHubService(tmp_path)
    sid = service.start_play_session({"p2_spec":"builtin:L0", "p2_fighter":"ichigo",
                                      "map_id":"standard_arena"})["session_id"]
    service.ready_play_session({"session_id":sid})
    def step(**options):
        return service.step_play_session({"session_id":sid, **options})["frames"][-1]
    before = step(steps=1)["fighters"][0]
    assert not before["move_has_hit_or_blocked"]
    assert before["can_ghost_step"]
    result = step(action=direction, steps=1)
    assert event in result["events"]
    assert result["fighters"][0]["qi"] == pytest.approx(before["qi"] - 60)
    assert service.rules["initial_qi"] == 0
    service.stop_play_session({"session_id":sid})


def test_dashboard_api_maps_live_filter_and_play_vs_ai(tmp_path: Path) -> None:
    root = tmp_path / "hub"
    src_root = default_data_dir().parent
    shutil.copytree(src_root / "data", root / "data")
    (root / "viewer").mkdir()
    shutil.copyfile(src_root / "viewer" / "dashboard.html", root / "viewer" / "dashboard.html")

    svc = ArenaHubService(root)
    cup = svc.results_dir / "api_cup"
    TournamentRunner(
        bots=["builtin:VERY_HARD", "builtin:HELL", "builtin:L1_SPAM_ATTACK"],
        fighters=("ichigo",),
        maps=("shumatsu_no_tani",),
        seeds_per_pair=1,
        isolated=False,
        output_dir=cup,
        replay_mode="compact",
        bootstrap=80,
    ).run()

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def get_json(path: str) -> dict:
            with urllib.request.urlopen(base + path, timeout=15) as r:
                assert r.status == 200
                return json.loads(r.read().decode("utf-8"))

        def post_json(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                base + path,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                assert r.status == 200
                return json.loads(r.read().decode("utf-8"))

        # 1. /api/maps exposes public + hidden original BVN maps
        maps_resp = get_json("/api/maps")
        m_ids = {m["map_id"] for m in maps_resp["maps"]}
        assert set(PUBLIC_MAPS).issubset(m_ids)
        assert set(HIDDEN_MAPS).issubset(m_ids)

        # 2. /api/bots returns clean 3-tier benchmark lineup (2 built-in COM + strong_benchmark_ready flag)
        bots_resp = get_json("/api/bots")
        assert [b["id"] for b in bots_resp["builtins"]] == ["COM_VeryHard", "COM_Hell"]
        assert bots_resp["strong_benchmark_ready"] is False

        # 3. /api/tournaments/<id>?exclude=L1_SpamAttack&anchor=COM_VeryHard live rescoring
        filtered = get_json("/api/tournaments/api_cup?exclude=L1_SpamAttack&anchor=COM_VeryHard")
        assert len(filtered["leaderboard"]) == 2
        assert filtered["total_ko_kills"] == sum(r["ko_kills"] for r in filtered["leaderboard"])
        assert filtered["filter_meta"]["excluded_bots"] == ["L1_SpamAttack"]
        vh = next(r for r in filtered["leaderboard"] if r["bot"] == "COM_VeryHard")
        assert vh["bt_elo"] == 0.0

        # 4. /api/replay transparently expands compact replay on disk
        expanded = post_json("/api/replay", {"tournament_id": "api_cup", "match_index": 0})
        assert expanded["format_version"] == "bvn_replay_v1"
        assert len(expanded["frames"]) > 10
        assert expanded["map"]["map_id"] == "shumatsu_no_tani"

        # Do not silently map legacy action 17 to a different move in a current room.
        from urllib.error import HTTPError
        for stale in ({}, {"input_protocol": 1}, {"input_protocol": 2}):
            with pytest.raises(HTTPError) as err:
                post_json("/api/play/start", stale)
            assert err.value.code == 400 and "旧版输入规则" in json.load(err.value)["error"]
        assert not svc._play_sessions

        # 5. A real HTTP human match never thinks, moves or damages while waiting/counting down.
        started = post_json(
            "/api/play/start",
            {
                "input_protocol": 3,
                "p1_fighter": "ichigo",
                "p2_fighter": "sasuke",
                "p2_spec": "builtin:VERY_HARD",
                "map_id": "seireitei",
                "seed": 123,
                "initial_qi": 100,  # explicit practice preset
            },
        )
        sid = started["session_id"]
        assert started["replay"]["map"]["map_id"] == "seireitei"
        assert started["replay"]["ruleset_id"] == "arena_live_v2"
        assert [f["qi"] for f in started["replay"]["frames"][0]["fighters"]] == [100, 100]
        early = {"session_id": sid, "action": 7}
        initial = svc._play_sessions[sid]["env"].current_snapshot_json()
        assert post_json("/api/play/step", early)["phase"] == "waiting_ready"
        ready = post_json("/api/play/ready", {"session_id": sid})
        assert ready["phase"] == "countdown" and ready["countdown_ms"] == 3000
        assert post_json("/api/play/ready", {"session_id": sid})["remaining_ms"] <= ready["remaining_ms"]
        assert post_json("/api/play/step", early)["frames"] == []
        assert svc._play_sessions[sid]["env"].current_snapshot_json() == initial
        time.sleep(ready["remaining_ms"] / 1000)
        jumped = post_json("/api/play/step", {"session_id": sid, "action": 3, "second_action": 0})
        assert [frame["fighters"][0]["last_action"] for frame in jumped["frames"]] == [3, 0]
        assert jumped["frames"][-1]["fighters"][0]["jumps_left"] == 1
        stepped = post_json("/api/play/step", {"session_id": sid, "action": 7, "steps": 4})
        assert len(stepped["frames"]) == 4
        assert all(frame["fighters"][0]["last_action"] == 7 for frame in stepped["frames"])
        stopped = post_json("/api/play/stop", {"session_id": sid})
        assert stopped["stopped"] is True
        assert len(stopped["replay"]["frames"]) >= 5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ==================== 5. SNAPSHOTS & HOST CLOCK ====================

def test_snapshot_manager_and_competition_clock(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "starter_kit"))
    try:
        from snapshots import SnapshotManager  # type: ignore[import-not-found]
        from clock import format_clock_message  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)

    sm = SnapshotManager(tmp_path / "snaps", "demo_bot", every_seconds=60.0, every_steps=1000)
    assert not sm.should_save(env_steps=500, wall_sec=30.0)
    assert sm.should_save(env_steps=1000, wall_sec=30.0)
    snap_dir = sm.save_onnx(
        lambda d, name: (d / "manifest.json").write_text(json.dumps({"name": name}), encoding="utf-8"),
        env_steps=1000,
        wall_sec=30.0,
        extra={"phase": "p1"},
    )
    meta = json.loads((snap_dir / "snapshot_meta.json").read_text(encoding="utf-8"))
    assert meta["env_steps"] == 1000 and meta["phase"] == "p1"
    assert not sm.should_save(env_steps=1500, wall_sec=60.0)
    assert sm.should_save(env_steps=2000, wall_sec=60.0)

    now = time.time()
    msg_before = format_clock_message(
        {"stage": "BVN Test", "start": now - 600, "deadline": now + 3600, "earliest": now + 1800},
        now,
    )
    assert "不能提前交卷" in msg_before
    msg_over = format_clock_message(
        {"stage": "BVN Test", "start": now - 7200, "deadline": now - 60},
        now,
    )
    assert "时间已到" in msg_over

    # Exercise clock.py CLI cleanly
    clk_file = tmp_path / "clock.json"
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(repo_root / "starter_kit" / "clock.py"), "--file", str(clk_file), "--init", "--minutes", "120", "--min-stop", "90"],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    assert clk_file.is_file() and "BVN AI Arena" in proc.stdout
    assert "不能提前交卷" in proc.stdout


def test_default_training_schedule_covers_each_pair_on_both_maps():
    vec = BvnVecEnv(num_envs=32, map_ids=PUBLIC_MAPS)
    assert len(set(zip(vec.matchups, vec.map_ids))) == 32
