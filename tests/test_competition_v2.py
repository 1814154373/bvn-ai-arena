"""Cross-entry regressions for the sports_v2 competition contract."""
import gzip
import json
import queue
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bvn_arena import (BvnDualEnv, BudgetedVecEnv, ROSTER, SubprocessBotRunner,
                       TournamentRunner, compute_ruleset_fingerprint, default_data_dir,
                       play_match, verify_training_receipt)
from bvn_arena.arena import SeriesResult, compute_bradley_terry_elo
from bvn_arena.bot_api import LatencyStats
from bvn_arena.constants import DECISION_TIMEOUT_MS, RULES
from bvn_arena.dashboard_server import ArenaHubService
from bvn_arena.replay import verify_replay


def make_bot(path, body):
    path.mkdir()
    (path / "bot.py").write_text(
        "from bvn_arena import FighterBot\nimport time, os\nclass Bot(FighterBot):\n"
        "    def act(self, obs, action_mask):\n        " + body +
        "\ndef create_bot(): return Bot()\n", encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("fid", ROSTER)
def test_native_unlimited_and_reset(fid):
    cfg = json.loads((default_data_dir() / "fighters" / f"{fid}.json").read_text(encoding="utf-8"))
    env = BvnDualEnv(fid, fid)
    for seed in (11, 12):
        a, b = env.reset(seed)
        assert a.shape == b.shape == (84,)
        assert a[0] == b[0] == a[9] == b[9] == 1
        for _ in range(3601):
            a, b, _, _, done, _ = env.step(0, 0)
            assert not done
        st = env.stats()
        assert st["total_frames"] == 3601
        assert st["winner"] == -1 and st["p1_hp"] == st["p2_hp"] == 2 * cfg["max_hp"]
        assert a[0] == b[0] == 1


@pytest.mark.parametrize("offset_ns,late", [(-1, False), (0, False), (1, True)])
def test_parent_clock_deadline(monkeypatch, offset_ns, late):
    # Deterministic boundary check through the parent act method. Real IPC is covered below.
    runner = object.__new__(SubprocessBotRunner)
    runner.disqualified = False
    runner.disqualify_reason = ""
    runner.hard_act_timeout_sec = DECISION_TIMEOUT_MS / 1000
    runner.latency = LatencyStats()
    runner._proc = None
    runner._resp_q = queue.Queue()
    start = 4_000_000
    runner._resp_q.put((b"O", struct.pack("<id", 7, 0.0), start + 250_000_000 + offset_ns))
    monkeypatch.setattr(runner, "_send", lambda *args: True)
    monkeypatch.setattr("bvn_arena.bot_api.time.monotonic_ns", lambda: start)
    assert runner.act(np.zeros(84)) == (0 if late else 7)
    assert runner.disqualified == late and runner.latency.timeouts == int(late)


@pytest.mark.parametrize("body,tag", [
    ("return True", "illegal_action"), ("return 19", "illegal_action"),
    ("raise RuntimeError('fixture')", "act_crash_or_error"), ("os._exit(2)", "act_crash_or_error"),
    ("time.sleep(.35); return 0", "act_hang_timeout"),
])
def test_actual_double_forfeit_and_replay(tmp_path, body, tag):
    bot = make_bot(tmp_path / "entrant", body)
    path = tmp_path / "round.replay.json"
    rec = play_match(bot, bot, replay_output_path=path)
    assert rec.p1_dq and rec.p2_dq and rec.winner == 0 and tag in rec.finish_reason
    assert rec.total_frames == 0
    assert rec.p1_hp_rem_pct == rec.p2_hp_rem_pct == 100
    if tag == "act_hang_timeout":
        assert rec.p1_timeouts == rec.p2_timeouts == 1
    archived = json.loads(path.read_text(encoding="utf-8"))
    assert len(archived["frames"]) == 1 and not archived["actions"]
    assert verify_replay(path)["finish_reason"] == rec.finish_reason


def test_real_worker_legal_under_deadline_and_reset(tmp_path):
    bot = make_bot(tmp_path / "entrant", "time.sleep(.10); return 7")
    with SubprocessBotRunner(bot) as runner:
        for seed in (1, 2):
            runner.reset("ichigo", "naruto", 0, seed)
            assert runner.act(np.zeros(84), np.ones(19)) == 7
            assert not runner.disqualified and runner.latency.max_ms >= 95
            if seed == 1:
                pid = runner._proc.pid
            else:
                assert runner._proc.pid != pid


def test_bo3_forfeits_seed_sides_and_replay(tmp_path):
    bad = make_bot(tmp_path / "bad", "return -1")
    dest = tmp_path / "cup"
    res = TournamentRunner([bad, "builtin:L2"], fighters=("sasuke",), output_dir=dest).run()
    assert res["total_series"] == 2 and res["total_matches"] == 4
    assert [r["score"] for r in res["series"]] == [[0, 2], [2, 0]]
    assert res["leaderboard"][0]["wins"] == 2 and res["leaderboard"][0]["round_wins"] == 4
    assert res["series"][0]["seed"] == res["series"][1]["seed"]
    assert res["matches"][0]["p1_bot"] == res["matches"][1]["p2_bot"]
    for match in res["matches"]:
        assert match["round_number"] in (1, 2)
        assert verify_replay(dest / match["replay_path"])["winner"] == match["winner"]


def test_stall_unequal_hp_is_unresolved(tmp_path):
    # Move the spawn points close, then stop after dealing damage. The watchdog
    # must preserve unequal HP without awarding a game or series point.
    data = tmp_path / "data"
    shutil.copytree(default_data_dir(), data)
    path = data / "rules" / "sports_v1.json"
    rules = json.loads(path.read_text(encoding="utf-8"))
    rules.update(stall_watchdog_frames=70, spawn_jitter_x=0)
    path.write_text(json.dumps(rules), encoding="utf-8")
    path = data / "maps" / "standard_arena.json"
    arena = json.loads(path.read_text(encoding="utf-8"))
    arena["spawn_p2_x"] = arena["spawn_p1_x"] + 55
    path.write_text(json.dumps(arena), encoding="utf-8")
    attack = make_bot(tmp_path / "once", "self.n = getattr(self, 'n', 0) + 1; return 7 if self.n == 1 else 0")
    idle = make_bot(tmp_path / "idle", "return 0")
    res = TournamentRunner([attack, idle], fighters=("ichigo",), data_dir=data).run()
    assert all(m["p1_hp"] != m["p2_hp"] for m in res["matches"])
    assert all(m["finish_reason"] == "technical_abort_no_damage" and not m["winner"] for m in res["matches"])
    for row in res["leaderboard"]:
        assert row["unresolved_series"] == 2 and row["bt_elo"] == 1500
        assert row["wins"] == row["losses"] == row["draws"] == 0


def test_canonical_json_kernel_binding_and_unlimited_receipt(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(default_data_dir(), data)
    fp = compute_ruleset_fingerprint(data)
    for path in data.rglob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        path.write_bytes(json.dumps(payload, sort_keys=True, indent=4).replace("\n", "\r\n").encode("utf-8"))
    assert fp == compute_ruleset_fingerprint(data)
    path = data / "rules" / "sports_v1.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["hp_multiplier"] += 1
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert fp != compute_ruleset_fingerprint(data)
    sub = tmp_path / "submission"
    # Exercise receipt metadata independently of generated training artifacts.
    sub.mkdir()
    (sub / "manifest.json").write_text(json.dumps({"type": "onnx", "model_path": "policy.onnx"}), encoding="utf-8")
    model = sub / "policy.onnx"
    model.write_bytes(b"receipt parser fixture only")
    audit = BudgetedVecEnv(num_envs=1)
    audit.reset_all()
    audit.step_batch([0], [0])
    audit.save_receipt(sub, "receipt-parser", model)
    receipt = json.loads((sub / "training_receipt.json").read_text(encoding="utf-8"))
    receipt.update(total_env_steps=2_000_000_000, wall_seconds=7200)
    (sub / "training_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert verify_training_receipt(str(sub))["wall_seconds"] == 7200
    receipt["kernel_sha256"] = "0" * 64
    (sub / "training_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="kernel"):
        verify_training_receipt(str(sub))
    env = BudgetedVecEnv(num_envs=1)
    assert np.isinf(env.remaining_steps) and env.max_wall_sec is None
    assert not env.budget_exhausted


def test_actual_archived_replay_survives_same_path_change(tmp_path):
    root = tmp_path / "arena"
    root.mkdir()
    shutil.copytree(default_data_dir(), root / "data")
    dest = root / "results" / "cup"
    (root / "submissions").mkdir()
    bot = make_bot(root / "submissions" / "bot", "return -1")
    res = TournamentRunner([bot, "builtin:L2"], fighters=("ichigo",), output_dir=dest).run()
    req = {"replay_path": str(dest / res["matches"][0]["replay_path"]), "archived": True}
    svc = ArenaHubService(root)
    old = svc.get_or_generate_replay(req)
    Path(bot, "bot.py").write_text("# updated", encoding="utf-8")
    assert svc.get_or_generate_replay(req) == old
    with pytest.raises(ValueError, match="unavailable"):
        svc.get_or_generate_replay({"archived": True, "p1_spec": bot})


def test_official_ppo_four_step_rejection(tmp_path):
    cmd = [sys.executable, "starter_kit/train_ppo_baseline.py", "--cpu", "--arch", "gru",
           "--num-envs", "4", "--total-steps", "4", "--name", "zero-update",
           "--out-dir", str(tmp_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert p.returncode != 0 and "GRU policy update" in p.stderr
    assert not list(tmp_path.rglob("policy.onnx")) and not list(tmp_path.rglob("training_receipt.json"))
