from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from bvn_arena import (
    DEFAULT_OBS_DELAY_FRAMES,
    NUM_ACTIONS,
    OBS_DIM,
    OBS_INDEX,
    ROSTER,
    Action,
    BudgetedVecEnv,
    BvnDualEnv,
    BvnSingleAgentEnv,
    BvnVecEnv,
    OnnxPolicyBot,
    SubprocessBotRunner,
    TournamentRunner,
    TrainingBudgetExhausted,
    compute_bradley_terry_elo,
    create_baseline_bot,
    default_data_dir,
    load_bot_from_spec,
    play_match,
    verify_training_receipt,
)
from bvn_arena.arena import _ensure_unique_names

REQUIRED_MOVES = {
    "attack_1",
    "attack_2",
    "attack_3",
    "air_attack",
    "skill_down",
    "skill_up",
    "ranged",
    "air_ranged",
    "skill_special_down",
    "skill_special_up",
    "throw",
    "bisha",
    "air_bisha",
    "bisha_up",
    "bisha_super",
}


def test_fighter_json_frame_table_integrity() -> None:
    data_dir = default_data_dir()
    rules = json.loads((data_dir / "rules" / "sports_v1.json").read_text(encoding="utf-8"))
    assert rules["fps"] == 60
    assert rules["obs_delay_frames"] == 15
    assert rules["obs_delay_ms"] == 250
    assert rules["allow_bankai"] is False
    assert rules["allow_assist"] is False
    assert rules["auto_direct"] is False
    assert rules["combo_burden"] is False
    assert rules["spawn_jitter_x"] > 0.0

    for fid in ROSTER:
        cfg = json.loads((data_dir / "fighters" / f"{fid}.json").read_text(encoding="utf-8"))
        assert cfg["id"] == fid
        moves = cfg["moves"]
        assert REQUIRED_MOVES.issubset(moves.keys()), f"{fid} missing required moves"
        for mname, m in moves.items():
            assert m["startup"] + m["active"] <= m["total_frames"], f"{fid}.{mname} frame overflow"
            assert m["cancel_window"][1] <= m["total_frames"], f"{fid}.{mname} cancel overflow"
            for c in m["cancel_on_hit"] + m["cancel_on_block"]:
                assert c in moves, f"{fid}.{mname} references missing cancel target {c}"
            if m["counter_followup"] is not None:
                assert m["counter_followup"] in moves


def test_roster_and_obs_delay_025s_fighter_and_projectiles() -> None:
    assert ROSTER == ("ichigo", "naruto", "sasuke", "uryuu")
    assert DEFAULT_OBS_DELAY_FRAMES == 15

    env = BvnDualEnv("ichigo", "uryuu", obs_delay_frames=15, seed=0)
    o1, o2 = env.reset(seed=0)
    assert o1.shape == (OBS_DIM,)
    assert o2.shape == (OBS_DIM,)

    init_opp_x = float(o1[OBS_INDEX["opp_x"]])
    o1, _, _, _, _, _ = env.step(Action.NOOP, Action.MOVE_RIGHT)
    assert abs(float(o1[OBS_INDEX["opp_x"]]) - init_opp_x) < 1e-6

    o1, o2, _, _, _, _ = env.step(Action.NOOP, Action.RANGED)
    for f in range(3, 16):
        o1, o2, _, _, _, _ = env.step(Action.NOOP, Action.NOOP)
        assert abs(float(o1[OBS_INDEX["opp_x"]]) - init_opp_x) < 1e-6
        if f >= 14:
            assert o2[OBS_INDEX["proj_start"]] == 1.0
            assert o1[OBS_INDEX["proj_start"]] == 0.0

    o1, _, _, _, _, _ = env.step(Action.NOOP, Action.NOOP)
    assert abs(float(o1[OBS_INDEX["opp_x"]]) - init_opp_x) > 1e-4

    for _ in range(13):
        o1, _, _, _, _, _ = env.step(Action.NOOP, Action.NOOP)
    assert o1[OBS_INDEX["proj_start"]] == 1.0
    assert o1[OBS_INDEX["proj_start"] + 1] == 1.0


def test_seed_symmetric_spawn_and_zero_leak_action_mask() -> None:
    e1 = BvnDualEnv("ichigo", "naruto", seed=101)
    e2 = BvnDualEnv("ichigo", "naruto", seed=202)
    o1_a, o2_a = e1.reset(seed=101)
    o1_b, o2_b = e2.reset(seed=202)
    # Distinct non-zero seeds produce distinct spawn spacing while staying strictly mirror-symmetric
    assert abs(float(o1_a[OBS_INDEX["self_x"]]) - float(o1_b[OBS_INDEX["self_x"]])) > 1e-3
    assert abs(float(o1_a[OBS_INDEX["self_x"]]) - float(o2_a[OBS_INDEX["self_x"]])) < 1e-5
    assert abs(float(o1_b[OBS_INDEX["self_x"]]) - float(o2_b[OBS_INDEX["self_x"]])) < 1e-5

    m1, m2 = e1.action_masks()
    assert m1.shape == (NUM_ACTIONS,) and m1.dtype == bool
    assert m1[Action.NOOP] and m1[Action.ATTACK] and m1[Action.GUARD]
    assert not m1[Action.BISHA]
    assert not m1[Action.BISHA_SUPER]
    assert not m1[Action.GHOST_RISE] and not m1[Action.GHOST_DOWN]
    assert not m1[Action.ESCAPE]
    assert not m1[Action.JUMP_DOWN]
    assert np.array_equal(m1, m2)


def test_exact_p1_p2_mirror_symmetry() -> None:
    env = BvnDualEnv("sasuke", "sasuke", obs_delay_frames=15, mirror_p2=True, seed=55)
    o1, o2 = env.reset(seed=55)
    assert np.allclose(o1, o2, atol=1e-5)
    seq = [Action.MOVE_RIGHT, Action.DASH, Action.ATTACK, Action.RANGED, Action.GUARD, Action.JUMP]
    for step in range(240):
        a = seq[(step // 6) % len(seq)]
        o1, o2, r1, r2, done, _ = env.step(a, a)
        assert np.allclose(o1, o2, atol=1e-4), f"Mirror obs diverged at step {step}"
        assert abs(r1 - r2) < 1e-5
        if done:
            break


def test_gymnasium_official_check_env() -> None:
    env = BvnSingleAgentEnv(fighter_id="sasuke", opp_fighter_id="uryuu")
    check_env(env, skip_render_check=True)
    _, info = env.reset(seed=7)
    assert "action_mask" in info and info["action_mask"].shape == (NUM_ACTIONS,)


def test_single_agent_env_stall_truncation_and_opponent_mask() -> None:
    from bvn_arena import FighterBot

    seen_masks: list[np.ndarray] = []

    class MaskCheckingDummy(FighterBot):
        name = "MaskChecker"

        def act(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
            assert action_mask is not None and action_mask.shape == (NUM_ACTIONS,) and action_mask.dtype == bool
            seen_masks.append(action_mask.copy())
            return int(Action.NOOP)

    env = BvnSingleAgentEnv(
        fighter_id="ichigo",
        opp_fighter_id="naruto",
        opponent=MaskCheckingDummy(),
        stall_watchdog_frames=12,
    )
    env.reset(seed=5)
    truncated = False
    for step_idx in range(20):
        _, _, terminated, truncated, info = env.step(int(Action.NOOP))
        assert not terminated
        if truncated:
            assert step_idx == 11 and "stats" in info
            break
    assert truncated and len(seen_masks) == 12


def test_vec_env_batch_stepping_and_masks() -> None:
    vec = BvnVecEnv(num_envs=16, obs_delay_frames=15)
    o1, o2 = vec.reset_all(base_seed=10)
    m1, m2 = vec.action_masks_all()
    assert o1.shape == (16, OBS_DIM) and m1.shape == (16, NUM_ACTIONS)
    rng = np.random.default_rng(10)
    for _ in range(30):
        a1 = rng.integers(0, NUM_ACTIONS, size=16)
        a2 = rng.integers(0, NUM_ACTIONS, size=16)
        o1, o2, dones, winners, dmg1, dmg2 = vec.step_batch(a1, a2)
        assert o1.shape == (16, OBS_DIM)
        assert np.all(np.isfinite(o1))


def test_bleach_reiatsu_burst_vs_naruto_substitution() -> None:
    for p2_fighter in ("ichigo", "naruto"):
        env = BvnDualEnv("ichigo", p2_fighter, obs_delay_frames=0, seed=0)
        o1, o2 = env.reset(seed=0, initial_qi_p2=100)
        for _ in range(38):
            o1, o2, _, _, _, _ = env.step(Action.MOVE_RIGHT, Action.MOVE_RIGHT)
        o1, o2, _, _, _, _ = env.step(Action.ATTACK, Action.NOOP)
        escaped = False
        for _ in range(15):
            a2 = Action.ESCAPE if o2[OBS_INDEX["self_can_escape"]] > 0.5 else Action.NOOP
            o1, o2, _, _, _, _ = env.step(Action.NOOP, a2)
            if env.stats()["p2_escapes"] >= 1:
                escaped = True
                break
        assert escaped, f"{p2_fighter} failed to trigger faction escape"


def test_guard_break_and_degenerate_baselines() -> None:
    env = BvnDualEnv("naruto", "ichigo", obs_delay_frames=0, seed=0)
    env.reset(seed=0)
    for _ in range(38):
        env.step(Action.MOVE_RIGHT, Action.MOVE_RIGHT)
    for step in range(260):
        a1 = Action.SKILL_SPECIAL_DOWN if step % 31 == 0 else Action.ATTACK
        env.step(a1, Action.GUARD)
        if env.stats()["p1_guard_breaks"] >= 1:
            break
    assert env.stats()["p1_guard_breaks"] >= 1

    # Verify degenerate sanity-check baselines exist and run cleanly
    b_atk = create_baseline_bot("L1_SPAM_ATTACK")
    b_rng = create_baseline_bot("L1_SPAM_RANGED")
    rec = play_match(b_atk, b_rng, p1_fighter="ichigo", p2_fighter="uryuu", seed=1)
    assert rec.total_frames > 0 and not rec.p1_dq and not rec.p2_dq


def test_identical_bots_strict_50_50_fairness_and_duplicate_names(tmp_path: Path) -> None:
    """GPT Audit Regression #1: Two identical bots MUST score exactly 50.0% vs 50.0%
    with identical BT-Elo (1500.0) and must NOT merge duplicate names in the leaderboard.
    """
    runner = TournamentRunner(
        bots=["builtin:L3", "builtin:L3"],
        seeds_per_pair=1,
        isolated=True,
        output_dir=tmp_path,
        save_replays=1,
    )
    res = runner.run()
    assert res["total_series"] == 16 * 2
    assert res["total_matches"] == sum(s["rounds"] for s in res["series"])
    assert all(2 <= s["rounds"] <= 3 and max(s["score"]) == 2 for s in res["series"])
    assert len(list((tmp_path / "replays").glob("*.replay.json.gz"))) == res["total_matches"]
    lb = res["leaderboard"]
    assert len(lb) == 2, "Duplicate bot names must be auto-disambiguated, never merged"
    assert lb[0]["bot"] != lb[1]["bot"]
    assert lb[0]["wins"] == lb[1]["wins"]
    assert lb[0]["losses"] == lb[1]["losses"]
    assert lb[0]["score_rate"] == 50.0
    assert lb[1]["score_rate"] == 50.0
    assert lb[0]["bt_elo"] == 1500.0
    assert lb[1]["bt_elo"] == 1500.0


def test_bradley_terry_elo_strict_order_invariance() -> None:
    """GPT Audit Regression #2: Reversing or shuffling match records must NOT alter Elo."""
    runner = TournamentRunner(
        bots=[create_baseline_bot("L1"), create_baseline_bot("L2"), create_baseline_bot("L3")],
        fighters=("ichigo", "naruto"),
        seeds_per_pair=1,
        isolated=False,
    )
    res = runner.run()
    names = [r["bot"] for r in res["leaderboard"]]
    # Reconstruct MatchRecord objects from result dicts
    from bvn_arena.arena import MatchRecord

    records = [MatchRecord(**m) for m in res["matches"]]
    elo_fwd = compute_bradley_terry_elo(names, records)
    elo_rev = compute_bradley_terry_elo(names, list(reversed(records)))
    shuffled = list(records)
    random.Random(777).shuffle(shuffled)
    elo_shuf = compute_bradley_terry_elo(names, shuffled)

    assert elo_fwd == elo_rev == elo_shuf
    assert elo_fwd["L3_Tactical"] > elo_fwd["L1_Random"]


def test_subprocess_referee_rejects_illegal_action_hangs_and_crashes(tmp_path: Path) -> None:
    """GPT Audit Regression #3: Isolated subprocess referee must reject illegal action 99,
    kill hanging bots without stalling, and catch reset() exceptions cleanly.
    """
    # 1. Illegal action 99 bot
    bad_act_dir = tmp_path / "bad_action_bot"
    bad_act_dir.mkdir()
    (bad_act_dir / "bot.py").write_text(
        "from bvn_arena import FighterBot\n"
        "class BadBot(FighterBot):\n"
        "    name = 'BadAction99'\n"
        "    def act(self, obs): return 99\n"
        "def create_bot(): return BadBot()\n",
        encoding="utf-8",
    )
    rec_ill = play_match(str(bad_act_dir), "builtin:L1", isolated=True, seed=1)
    assert rec_ill.p1_dq is True
    assert rec_ill.p1_illegal_actions >= 1
    assert "illegal_action" in rec_ill.finish_reason
    assert rec_ill.winner == 2

    # 2. Infinite loop hanging bot
    hang_dir = tmp_path / "hang_bot"
    hang_dir.mkdir()
    (hang_dir / "bot.py").write_text(
        "import time\n"
        "from bvn_arena import FighterBot\n"
        "class HangBot(FighterBot):\n"
        "    name = 'HangForever'\n"
        "    def act(self, obs):\n"
        "        while True: time.sleep(0.1)\n"
        "def create_bot(): return HangBot()\n",
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    rec_hang = play_match(str(hang_dir), "builtin:L1", isolated=True, seed=1)
    dt = time.perf_counter() - t0
    assert dt < 4.0, f"Referee hung too long on infinite-loop bot ({dt:.2f}s)"
    assert rec_hang.p1_dq is True
    assert "hang_timeout" in rec_hang.finish_reason
    assert rec_hang.winner == 2

    # 3. Crash inside reset() bot
    crash_dir = tmp_path / "crash_reset_bot"
    crash_dir.mkdir()
    (crash_dir / "bot.py").write_text(
        "from bvn_arena import FighterBot\n"
        "class CrashResetBot(FighterBot):\n"
        "    name = 'CrashOnReset'\n"
        "    def reset(self, *args, **kwargs): raise RuntimeError('boom')\n"
        "    def act(self, obs): return 0\n"
        "def create_bot(): return CrashResetBot()\n",
        encoding="utf-8",
    )
    rec_crash = play_match(str(crash_dir), "builtin:L1", isolated=True, seed=1)
    assert rec_crash.p1_dq is True
    assert "reset_failed" in rec_crash.finish_reason
    assert rec_crash.winner == 2


def test_tournament_enforces_pure_rl_track() -> None:
    """GPT Audit Regression #4: tournament --track pure_rl must reject non-ONNX bots."""
    runner = TournamentRunner(
        bots=["builtin:L2", "builtin:L3"],
        fighters=("ichigo",),
        track="pure_rl",
        isolated=True,
    )
    with pytest.raises(ValueError, match="pure_rl"):
        runner.run()


def test_budgeted_vec_env_exact_cap_and_receipt(tmp_path: Path) -> None:
    """GPT Audit Regression #5: Official BudgetedVecEnv must enforce hard step limits and write receipt."""
    benv = BudgetedVecEnv(num_envs=4, max_env_steps=20, max_wall_sec=60.0, base_seed=5)
    benv.reset_all()
    a = np.zeros(4, dtype=np.uint8)
    for _ in range(5):
        benv.step_batch(a, a)
    assert benv.total_env_steps == 20
    assert benv.remaining_steps == 0
    with pytest.raises(TrainingBudgetExhausted):
        benv.step_batch(a, a)
    rp = benv.save_receipt(tmp_path, bot_name="test_bot")
    data = json.loads(rp.read_text(encoding="utf-8"))
    assert data["total_env_steps"] == 20
    assert len(data["ruleset_fingerprint"]) == 64


def test_pytorch_cuda_matrix():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    out_gpu = torch.randn(32, OBS_DIM, device="cuda") @ torch.randn(OBS_DIM, NUM_ACTIONS, device="cuda")
    assert out_gpu.shape == (32, NUM_ACTIONS) and torch.isfinite(out_gpu).all()


def test_stateful_gru_framestack_onnx_bots(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")

    # A. Recurrent GRU ONNX policy: (obs [1, 84], h_in [1, 1, 32]) -> (logits [1, 21], h_out [1, 1, 32])
    class GruActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = torch.nn.GRU(OBS_DIM, 32, batch_first=True)
            self.head = torch.nn.Linear(32, NUM_ACTIONS)

        def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
            out, h_out = self.gru(obs.unsqueeze(1), h_in)
            return self.head(out.squeeze(1)), h_out

    gru_dir = tmp_path / "gru_bot"
    gru_dir.mkdir()
    torch.onnx.export(
        GruActor().eval(),
        (torch.zeros(1, OBS_DIM), torch.zeros(1, 1, 32)),
        str(gru_dir / "policy.onnx"),
        input_names=["obs", "h_in"],
        output_names=["logits", "h_out"],
        external_data=False,
    )
    (gru_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": "TestGruOnnx",
                "type": "onnx",
                "model_path": "policy.onnx",
                "deterministic": True,
                "mask_invalid_actions": True,
            }
        ),
        encoding="utf-8",
    )

    gru_bot = load_bot_from_spec(str(gru_dir))
    assert isinstance(gru_bot, OnnxPolicyBot)
    assert len(gru_bot.state_inputs) == 1
    gru_bot.reset("ichigo", "naruto", 0, 1)
    # Test masking: allow ONLY action 7
    only_atk = np.zeros(NUM_ACTIONS, dtype=bool)
    only_atk[7] = True
    assert gru_bot.act(np.ones(OBS_DIM, dtype=np.float32), only_atk) == 7
    # Hidden state must be non-zero after stepping and zeroed after reset()
    assert float(np.abs(gru_bot._states[0]).sum()) > 1e-6
    gru_bot.reset("ichigo", "naruto", 0, 1)
    assert float(np.abs(gru_bot._states[0]).sum()) == 0.0

    # Also verify GRU ONNX runs cleanly inside isolated SubprocessBotRunner under pure_rl track!
    with SubprocessBotRunner(str(gru_dir), required_track="pure_rl") as runner:
        assert runner.load_error is None and runner.is_onnx
        runner.reset("ichigo", "naruto", 0, 1)
        assert runner.act(np.zeros(OBS_DIM, dtype=np.float32), only_atk) == 7

    # B. Frame-stacking ONNX policy: obs_seq [1, 4, 84] -> logits [1, 21]
    class StackActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Linear(4 * OBS_DIM, NUM_ACTIONS)

        def forward(self, obs_seq: torch.Tensor):
            return self.net(obs_seq.reshape(1, -1))

    stack_dir = tmp_path / "stack_bot"
    stack_dir.mkdir()
    torch.onnx.export(
        StackActor().eval(),
        (torch.zeros(1, 4, OBS_DIM),),
        str(stack_dir / "policy.onnx"),
        input_names=["obs_seq"],
        output_names=["logits"],
        external_data=False,
    )
    (stack_dir / "manifest.json").write_text(
        json.dumps({"name": "TestStackOnnx", "type": "onnx", "model_path": "policy.onnx", "deterministic": True}),
        encoding="utf-8",
    )
    stack_bot = load_bot_from_spec(str(stack_dir))
    assert isinstance(stack_bot, OnnxPolicyBot)
    assert stack_bot.history_len == 4
    stack_bot.reset("ichigo", "naruto", 0, 1)
    a = stack_bot.act(np.ones(OBS_DIM, dtype=np.float32))
    assert 0 <= a < NUM_ACTIONS


def test_ensure_unique_names_adversarial_collisions() -> None:
    """GPT Audit Re-check #1: ['A', 'A', 'A#1'] and chained collisions must never duplicate."""
    for case in (
        ["A", "A", "A#1"],
        ["A", "A#1", "A", "A#2"],
        ["X#1", "X", "X", "X#2", "X"],
        ["Bot", "Bot"],
    ):
        res = _ensure_unique_names(case)
        assert len(res) == len(case)
        assert len(set(res)) == len(case), f"Duplicate produced for {case} -> {res}"


def test_pure_rl_receipt_verification_all_tamper_cases(tmp_path: Path) -> None:
    """GPT Audit Re-check #2: pure_rl must reject missing, over-budget, mismatched-rule,
    mismatched-delay, or SHA-256 tampered ONNX receipts in BOTH validate and tournament.
    """
    torch = pytest.importorskip("torch")

    def make_valid_bot(sub_dir: Path, name: str) -> Path:
        sub_dir.mkdir(parents=True, exist_ok=True)
        net = torch.nn.Sequential(torch.nn.Linear(OBS_DIM, NUM_ACTIONS)).eval()
        onnx_p = sub_dir / "policy.onnx"
        torch.onnx.export(
            net,
            (torch.zeros(1, OBS_DIM),),
            str(onnx_p),
            input_names=["obs"],
            output_names=["logits"],
            external_data=False,
        )
        (sub_dir / "manifest.json").write_text(
            json.dumps({"name": name, "type": "onnx", "model_path": "policy.onnx", "deterministic": True}),
            encoding="utf-8",
        )
        benv = BudgetedVecEnv(num_envs=4, max_env_steps=16, max_wall_sec=60.0, base_seed=1)
        benv.reset_all()
        a = np.zeros(4, dtype=np.uint8)
        benv.step_batch(a, a)
        benv.save_receipt(sub_dir, bot_name=name, model_path=onnx_p)
        return sub_dir

    valid_dir = make_valid_bot(tmp_path / "valid_bot", "ValidBot")
    rec = verify_training_receipt(str(valid_dir), max_env_steps=100, max_wall_sec=60.0)
    assert rec["total_env_steps"] == 4

    receipt_path = valid_dir / "training_receipt.json"
    receipt_path.write_text(json.dumps({**rec, "wall_seconds": float("nan")}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid wall_seconds"):
        verify_training_receipt(str(valid_dir))
    receipt_path.write_text(json.dumps(rec), encoding="utf-8")

    # 1. Missing receipt -> rejected by verify_training_receipt AND TournamentRunner(track='pure_rl')
    no_rec = make_valid_bot(tmp_path / "no_receipt", "NoReceipt")
    (no_rec / "training_receipt.json").unlink()
    with pytest.raises(ValueError, match="Missing required training_receipt.json"):
        verify_training_receipt(str(no_rec))
    with pytest.raises(ValueError, match="training_receipt.json"):
        TournamentRunner(bots=[str(valid_dir), str(no_rec)], fighters=("ichigo",), track="pure_rl").run()

    # 2. Over step budget -> rejected
    with pytest.raises(ValueError, match="step budget exceeded"):
        verify_training_receipt(str(valid_dir), max_env_steps=2)

    # 3. Wrong ruleset fingerprint -> rejected
    bad_fp = make_valid_bot(tmp_path / "bad_fp", "BadFp")
    r_data = json.loads((bad_fp / "training_receipt.json").read_text(encoding="utf-8"))
    r_data["ruleset_fingerprint"] = "0000000000000000"
    (bad_fp / "training_receipt.json").write_text(json.dumps(r_data), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_training_receipt(str(bad_fp))

    # 4. Wrong obs_delay_frames -> rejected
    bad_delay = make_valid_bot(tmp_path / "bad_delay", "BadDelay")
    r_data = json.loads((bad_delay / "training_receipt.json").read_text(encoding="utf-8"))
    r_data["obs_delay_frames"] = 0
    (bad_delay / "training_receipt.json").write_text(json.dumps(r_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Observation delay mismatch"):
        verify_training_receipt(str(bad_delay))

    # 5. Tampered model_sha256 -> rejected
    tampered = make_valid_bot(tmp_path / "tampered", "Tampered")
    (tampered / "policy.onnx").write_bytes((tampered / "policy.onnx").read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_training_receipt(str(tampered))


def test_invalid_training_budgets(tmp_path):
    for limit in (float("nan"), float("inf"), -1):
        with pytest.raises(ValueError, match="max_wall_sec"):
            BudgetedVecEnv(max_wall_sec=limit)
        with pytest.raises(ValueError, match="max_wall_sec"):
            verify_training_receipt(str(tmp_path), max_wall_sec=limit)

    trainer = Path(__file__).resolve().parents[1] / "starter_kit" / "train_ppo_baseline.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(trainer), "--cpu", "--num-envs", "8",
         "--total-steps", "7", "--out-dir", str(tmp_path)],
        capture_output=True, timeout=60,
    )
    assert proc.returncode != 0 and b"--total-steps >= --num-envs" in proc.stderr
    assert not list(tmp_path.iterdir())


def test_budget_snapshot_keeps_clock_running_and_finalization_is_terminal(tmp_path, monkeypatch):
    from types import SimpleNamespace
    now = 10.0
    monkeypatch.setattr("bvn_arena.budget.time", SimpleNamespace(perf_counter=lambda: now))
    env = BudgetedVecEnv(num_envs=1, max_wall_sec=1, log_interval_steps=1)
    env.reset_all()
    first = env.build_receipt("test")
    now += 0.5
    env.step_batch([0], [0])
    assert env.wall_seconds == 0.5 and first["curve"] == []
    now += 0.5
    assert env.budget_exhausted
    with pytest.raises(TrainingBudgetExhausted):
        env.step_batch([0], [0])

    for save in (True, False):
        env = BudgetedVecEnv(num_envs=1, max_wall_sec=60)
        env.reset_all()
        env.step_batch([0], [0])
        if save:
            env.save_receipt(tmp_path, "test")
        else:
            env.freeze_clock()
        now += 1
        env.reset_all()
        assert env.budget_exhausted and env.remaining_steps == 0
        assert env.freeze_clock() == 0
        with pytest.raises(TrainingBudgetExhausted):
            env.step_batch([0], [0])
        assert env.total_env_steps == 1


@pytest.mark.parametrize("arch", ["gru", "mlp"])
def test_training_3s_wall_timeout_gracefully_saves_valid_pure_rl_bot(tmp_path: Path, arch: str) -> None:
    """GPT Audit Re-check #3: Hitting a 3-second wall-time limit mid-training must exit 0,
    export policy.onnx + manifest.json + training_receipt.json, and pass strict pure_rl audit.
    """
    trainer = Path(__file__).resolve().parents[1] / "starter_kit" / "train_ppo_baseline.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(trainer),
            "--name",
            "timeout_gru_test",
            "--arch",
            arch,
            "--seq-len",
            "16",
            "--hidden",
            "64",
            "--num-envs",
            "16",
            "--rollout-len",
            "64",
            "--total-steps",
            "5000000",
            "--max-wall-sec",
            "3.0",
            "--out-dir",
            str(tmp_path),
            "--cpu",
        ],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "gbk:strict"},
        timeout=60,
    )
    assert proc.returncode == 0, f"Trainer crashed on 3s timeout:\n{proc.stderr}\n{proc.stdout}"
    sub_dir = tmp_path / "timeout_gru_test"
    assert (sub_dir / "policy.onnx").is_file()
    assert (sub_dir / "manifest.json").is_file()
    assert (sub_dir / "training_receipt.json").is_file()

    rec = verify_training_receipt(str(sub_dir), max_env_steps=5_000_000, max_wall_sec=3.0)
    assert rec["total_env_steps"] > 0
    assert rec["wall_seconds"] <= 5.0
    assert rec["meta"]["seq_len"] == (16 if arch == "gru" else 1)

    with SubprocessBotRunner(str(sub_dir), required_track="pure_rl") as runner:
        assert runner.load_error is None and runner.is_onnx
        runner.reset("ichigo", "naruto", 0, 1)
        a = runner.act(np.zeros(OBS_DIM, dtype=np.float32))
        assert 0 <= a < NUM_ACTIONS


def test_dashboard_hub_service_telemetry_and_on_demand_replay(tmp_path: Path) -> None:
    """Verify enriched KO kill / HP lost telemetry and deterministic on-demand replay generation."""
    import shutil
    from bvn_arena.dashboard_server import ArenaHubService
    from bvn_arena.event_registry import MODEL_FILES

    out_cup = tmp_path / "results" / "test_cup"
    runner = TournamentRunner(
        bots=["builtin:L1_SPAM_ATTACK", "builtin:L3"],
        fighters=("ichigo", "naruto"),
        seeds_per_pair=1,
        isolated=False,
        output_dir=out_cup,
        save_replays=0,
    )
    res = runner.run()
    lb = res["leaderboard"]
    for row in lb:
        assert "ko_kills" in row and "ko_deaths" in row
        assert "total_damage_dealt" in row and "total_hp_lost" in row
        assert "net_hp_diff" in row

    # Use the shipped references without reading the organizer's active season or seats.
    shutil.copytree(default_data_dir(), tmp_path / "data")
    project = Path(__file__).resolve().parents[1]
    refs = ["submissions/medium_rl_benchmark", "submissions/strong_rl_benchmark"]
    for ref in refs:
        (tmp_path / ref).mkdir(parents=True)
        for filename in MODEL_FILES:
            shutil.copyfile(project / ref / filename, tmp_path / ref / filename)
    svc = ArenaHubService(tmp_path)
    bots_payload = svc.list_bots()
    assert bots_payload["event_id"] is None
    assert [b["spec"] for b in bots_payload["builtins"]] == ["builtin:HELL"]
    assert [b["spec"] for b in bots_payload["submissions"] if b["receipt_valid"]] == refs
    assert bots_payload["benchmarks_ready"] and bots_payload["strong_benchmark_ready"]
    replay_str = svc.get_or_generate_replay(
        {
            "p1_spec": "builtin:L3",
            "p2_spec": "builtin:L1_SPAM_ATTACK",
            "p1_fighter": "ichigo",
            "p2_fighter": "naruto",
            "seed": 42,
            "obs_delay_frames": 15,
        }
    )
    rep = json.loads(replay_str)
    assert rep["format_version"] == "bvn_replay_v1"
    assert len(rep["frames"]) > 10
    assert rep["stats"]["p1_damage_dealt"] >= 0.0


def test_bvn_local_assets_manifest() -> None:
    """Verify locally installed, optional presentation assets; fail on an incomplete asset tree."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from bvn_arena.dashboard_server import ArenaHubService, make_handler

    svc = ArenaHubService()
    if not (svc.viewer_dir / "assets").is_dir():
        pytest.skip("Optional local presentation assets not distributed with the source repository")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/assets/maps/manifest.json", timeout=5) as r:
            assert r.status == 200
            maps = json.loads(r.read().decode("utf-8"))
            assert len(maps) >= 8
        with urllib.request.urlopen(f"{base}/assets/vfx/manifest.json", timeout=5) as r:
            vfx = json.loads(r.read().decode("utf-8"))
            assert {"slash", "reiatsu", "substitution", "ghost_step", "ko_bg"}.issubset(vfx.keys())
        for fid in ("ichigo", "naruto", "sasuke", "uryuu"):
            with urllib.request.urlopen(f"{base}/assets/fighters/{fid}.json", timeout=5) as r:
                fm = json.loads(r.read().decode("utf-8"))
                assert len(fm["frames"]) >= 80 and "idle" in fm["anims"] and "bisha" in fm["anims"]
            with urllib.request.urlopen(f"{base}/assets/portraits/{fid}_hud.png", timeout=5) as r:
                assert r.status == 200 and r.read(4) == b"\x89PNG"
        with urllib.request.urlopen(f"{base}/assets/audio/sfx/ko.mp3", timeout=5) as r:
            assert r.status == 200 and len(r.read()) > 1000
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_bvn_static_serving_security_without_media(tmp_path: Path) -> None:
    """Exercise the actual HTTP route with our own fixture, even in a clean clone without original media."""
    import shutil
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    from bvn_arena.dashboard_server import ArenaHubService, make_handler

    shutil.copytree(default_data_dir(), tmp_path / "data")
    assets = tmp_path / "viewer" / "assets"
    assets.mkdir(parents=True)
    (assets / "fixture.json").write_text('{"fixture": true}', encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside the public asset root", encoding="utf-8")
    svc = ArenaHubService(project_root=tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/assets/fixture.json", timeout=5) as r:
            assert r.status == 200 and json.loads(r.read()) == {"fixture": True}
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/assets/missing.png", timeout=5)
        assert exc.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/assets/..%2F..%2Foutside.txt", timeout=5)
        assert exc.value.code == 403
        # The directory-wide ignore does not weaken the route's security guarantees.
        # A second check with no actual asset tree exercises the source-only clone case.
        svc.viewer_dir = tmp_path / "absent_viewer"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/assets/..%2F..%2Foutside.txt", timeout=5)
        assert exc.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/assets/fixture.json", timeout=5)
        assert exc.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_default_data_dir_prefers_checkout_over_editable_resources_mirror(tmp_path: Path, monkeypatch) -> None:
    """Editable source checkouts must keep reading repo data/ and viewer/ even if _resources exists."""
    import bvn_arena.constants as constants_mod

    fake_pkg = tmp_path / "python" / "bvn_arena"
    (fake_pkg / "_resources" / "data" / "rules").mkdir(parents=True)
    (fake_pkg / "_resources" / "data" / "rules" / "sports_v1.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "rules").mkdir(parents=True)
    (tmp_path / "data" / "rules" / "sports_v1.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='bvn-ai-arena'\n", encoding="utf-8")
    monkeypatch.setattr(constants_mod, "__file__", str(fake_pkg / "constants.py"))
    assert constants_mod.default_data_dir() == tmp_path / "data"

    # Non-editable site-packages install must still resolve its packaged _resources/data.
    wheel_pkg = tmp_path / "venv" / "Lib" / "site-packages" / "bvn_arena"
    (wheel_pkg / "_resources" / "data" / "rules").mkdir(parents=True)
    (wheel_pkg / "_resources" / "data" / "rules" / "sports_v1.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(constants_mod, "__file__", str(wheel_pkg / "constants.py"))
    assert constants_mod.default_data_dir() == wheel_pkg / "_resources" / "data"


def test_cuda_ppo_training_and_pure_rl_validation(tmp_path: Path) -> None:
    """Exercise end-to-end GPU GRU training, ONNX export, receipt verification, and pure_rl validation."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    trainer = Path(__file__).resolve().parents[1] / "starter_kit" / "train_ppo_baseline.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(trainer),
            "--name",
            "cuda_smoke_gru",
            "--arch",
            "gru",
            "--hidden",
            "16",
            "--seq-len",
            "8",
            "--num-envs",
            "8",
            "--rollout-len",
            "16",
            "--total-steps",
            "256",
            "--ppo-epochs",
            "1",
            "--num-minibatches",
            "1",
            "--seed",
            "77",
            "--opponent",
            "builtin:L2",
            "--opponent",
            "selfplay",
            "--deterministic-eval",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, f"CUDA training failed:\n{proc.stderr}\n{proc.stdout}"
    sub_dir = tmp_path / "cuda_smoke_gru"
    rec = verify_training_receipt(str(sub_dir))
    assert rec["total_env_steps"] == 256
    assert rec["meta"]["device"] == "cuda"
    assert rec["meta"]["completed_updates"] >= 2
    with SubprocessBotRunner(str(sub_dir), required_track="pure_rl") as runner:
        assert runner.load_error is None and runner.is_onnx
        runner.reset("ichigo", "naruto", 0, 77)
        a = runner.act(np.zeros(OBS_DIM, dtype=np.float32), np.ones(NUM_ACTIONS, dtype=bool))
        assert 0 <= a < NUM_ACTIONS and not runner.disqualified


def test_original_com_very_hard_and_hell_benchmarks() -> None:
    """Verify original-game VERY HARD (low-tier) & HELL (mid-tier) Arena benchmarks."""
    from bvn_arena.baselines import ComHellBot, ComVeryHardBot, _FIGHTER_MOVE_NAMES
    from bvn_arena.dashboard_server import BUILTIN_SPECS

    # 1. Exact move-name table alignment with fighter JSONs (prevents move_id drift)
    data_dir = default_data_dir()
    for fid in ROSTER:
        cfg = json.loads((data_dir / "fighters" / f"{fid}.json").read_text(encoding="utf-8"))
        assert _FIGHTER_MOVE_NAMES[fid] == tuple(sorted(cfg["moves"].keys()))

    # 2. Aliases, spec loader, and dashboard registration
    assert isinstance(create_baseline_bot("VERY_HARD"), ComVeryHardBot)
    assert isinstance(create_baseline_bot("COM_VERY_HARD"), ComVeryHardBot)
    assert isinstance(create_baseline_bot("HELL"), ComHellBot)
    assert isinstance(create_baseline_bot("COM_HELL"), ComHellBot)
    assert load_bot_from_spec("builtin:VERY_HARD").name == "COM_VeryHard"
    assert load_bot_from_spec("builtin:HELL").name == "COM_Hell"
    spec_set = {spec for _, spec, _ in BUILTIN_SPECS}
    assert {"builtin:VERY_HARD", "builtin:HELL"}.issubset(spec_set)

    # 3. Isolated subprocess legality + determinism across all 4 fighters x 2 sides
    for spec in ("builtin:VERY_HARD", "builtin:HELL"):
        with SubprocessBotRunner(spec, required_track="open") as runner:
            assert runner.load_error is None
            for fid in ROSTER:
                for side in (0, 1):
                    env = BvnDualEnv(fid, "ichigo", seed=17)
                    o1, o2 = env.reset(seed=17)
                    runner.reset(fid, "ichigo", side, 17)
                    obs = o1 if side == 0 else o2
                    for _ in range(30):
                        m1, m2 = env.action_masks()
                        a = runner.act(obs, m1 if side == 0 else m2)
                        assert 0 <= a < NUM_ACTIONS and not runner.disqualified
                        o1, o2, _, _, done, _ = env.step(a if side == 0 else 0, a if side == 1 else 0)
                        obs = o1 if side == 0 else o2
                        if done:
                            break

    # 4. Self-mirror strict 50:50 fairness & ladder ordering (COM_Hell > COM_VeryHard)
    mirror = TournamentRunner(
        bots=["builtin:HELL", "builtin:HELL"],
        fighters=("ichigo", "sasuke"),
        seeds_per_pair=1,
        isolated=False,
        save_replays=0,
    ).run()
    assert all(r["score_rate"] == 50.0 and r["bt_elo"] == 1500.0 and r["unresolved_series"] == 0 for r in mirror["leaderboard"])

    ladder = TournamentRunner(
        bots=[create_baseline_bot("VERY_HARD"), create_baseline_bot("HELL")],
        seeds_per_pair=1,
        isolated=False,
        save_replays=0,
    ).run()
    by_name = {r["bot"]: r for r in ladder["leaderboard"]}
    assert by_name["COM_Hell"]["unresolved_series"] == 0
    assert by_name["COM_VeryHard"]["unresolved_series"] == 0
    assert by_name["COM_Hell"]["score_rate"] > by_name["COM_VeryHard"]["score_rate"]
    assert by_name["COM_Hell"]["bt_elo"] > by_name["COM_VeryHard"]["bt_elo"]
