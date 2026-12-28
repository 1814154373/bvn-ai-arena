"""Regression checks against the actual worker and policy runner."""
import json
import numpy as np
import pytest
from bvn_arena import play_match
from bvn_arena.bot_api import OnnxPolicyBot, SubprocessBotRunner
from bvn_arena.replay import verify_replay


@pytest.mark.parametrize("deterministic", [True, False])
def test_mask_excludes_even_extreme_finite_logits(tmp_path, deterministic):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    output = numpy_helper.from_array(np.full((1, 21), -2e9, dtype=np.float32))
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["logits"], value=output)], "low",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 84])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 21])],
    )
    path = tmp_path / "policy.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), path)
    bot = OnnxPolicyBot(str(path), deterministic=deterministic, mask_invalid_actions=True)
    mask = np.zeros(21, dtype=bool)
    mask[7] = True
    assert bot.act(np.zeros(84), mask) == 7


def test_worker_logging_does_not_block_decision(tmp_path):
    (tmp_path / "bot.py").write_text(
        "from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs):\n        print('x' * 262144)\n        return 7\n"
        "def create_bot(): return Entry()\n",
        encoding="utf-8",
    )
    with SubprocessBotRunner(str(tmp_path)) as runner:
        runner.reset("ichigo", "naruto", 0, 1)
        assert runner.act(np.zeros(84)) == 7, runner.disqualify_reason
        assert runner.latency.timeouts == 0


def test_forfeit_evidence_must_match_recorded_verdict(tmp_path):
    (tmp_path / "bot.py").write_text(
        "from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs): return True\ndef create_bot(): return Entry()\n",
        encoding="utf-8",
    )
    path = tmp_path / "round.json"
    play_match(str(tmp_path), "builtin:L2", replay_output_path=path)
    assert verify_replay(path)["winner"] == 2
    data = json.loads(path.read_text(encoding="utf-8"))
    for side, key, value in [
        ("p1", "illegal_actions", 0), ("p2", "timeouts", 1),
        ("p2", "max_ms", 251), ("p1", "decision_calls", -1),
        ("p2", "reason", "unexpected"), ("p1", "max_ms", float("nan")),
    ]:
        original = data["adjudication"][side][key]
        data["adjudication"][side][key] = value
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_replay(path)
        data["adjudication"][side][key] = original


def test_malformed_and_escaping_manifests_fail_cleanly(tmp_path):
    from bvn_arena.bot_api import load_bot_from_spec

    bad_json = tmp_path / "non_dict"
    bad_json.mkdir()
    (bad_json / "manifest.json").write_text("[]", encoding="utf-8")
    with SubprocessBotRunner(str(bad_json), required_track="pure_rl") as runner:
        assert runner.load_error is not None and runner.disqualified
    with pytest.raises(ValueError, match="JSON object"):
        load_bot_from_spec(str(bad_json))

    escape = tmp_path / "escape"
    escape.mkdir()
    (tmp_path / "outside.onnx").write_bytes(b"not-a-valid-model")
    (escape / "manifest.json").write_text(
        json.dumps({"type": "onnx", "model_path": "../outside.onnx"}),
        encoding="utf-8",
    )
    with SubprocessBotRunner(str(escape), required_track="pure_rl") as runner:
        assert runner.load_error is not None and "submission directory" in runner.load_error
    with pytest.raises(ValueError, match="submission directory"):
        load_bot_from_spec(str(escape))


def test_open_track_submission_identity_covers_helpers_and_normalizes_eol(tmp_path):
    from bvn_arena.bot_api import submission_identity

    sub = tmp_path / "open_bot"
    (sub / "utils").mkdir(parents=True)
    (sub / "bot.py").write_bytes(b"from utils.helper import ACT\n")
    (sub / "utils" / "helper.py").write_bytes(b"ACT = 7\n")
    (sub / "weights.bin").write_bytes(b"\x01\x02\x03\x04")
    (sub / "__pycache__").mkdir()
    (sub / "__pycache__" / "bot.cpython-313.pyc").write_bytes(b"ignored")

    id_lf = submission_identity(str(sub))
    assert set(id_lf.keys()) == {"bot.py", "utils/helper.py", "weights.bin"}

    # Switching text files to CRLF must produce the exact same digest across OSes.
    (sub / "bot.py").write_bytes(b"from utils.helper import ACT\r\n")
    (sub / "utils" / "helper.py").write_bytes(b"ACT = 7\r\n")
    assert submission_identity(str(sub)) == id_lf

    # Modifying a helper or binary asset must change the recorded identity.
    (sub / "utils" / "helper.py").write_bytes(b"ACT = 8\n")
    assert submission_identity(str(sub)) != id_lf


def test_legacy_19_logit_policy_fails_before_first_decision(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    output = numpy_helper.from_array(np.zeros((1, 19), dtype=np.float32))
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["logits"], value=output)], "historical",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 84])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 19])],
    )
    path = tmp_path / "historical.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), path)
    with pytest.raises(ValueError, match="action space 19.*21 actions"):
        OnnxPolicyBot(path)


def test_old_models_are_archived_not_loaded():
    from pathlib import Path
    from bvn_arena.bot_api import historical_submission_reason, load_bot_from_spec
    from bvn_arena.budget import verify_training_receipt

    root = Path(__file__).resolve().parent / "legacy_models"
    for name in ("ppo_gru_baseline", "sports_v2_reference", "sports_v3_reference"):
        path = root / name
        assert historical_submission_reason(path)
        for spec in (path, path / "policy.onnx"):
            with pytest.raises(ValueError):
                load_bot_from_spec(str(spec))
        with pytest.raises(ValueError):
            verify_training_receipt(str(path))


def test_action_19_replay_and_historical_compact_refusal(tmp_path):
    from bvn_arena.replay import expand_replay, strip_replay_frames

    sub = tmp_path / "down"
    sub.mkdir()
    (sub / "bot.py").write_text(
        "from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs): return 19\n"
        "def create_bot(): return Entry()\n",
        encoding="utf-8",
    )
    # Fixed four-frame fixture: check the action protocol, not a slow
    # watchdog-length fight. At frame 5, P2 deliberately returns an illegal
    # value, which must be penalized by the actual referee.
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "bot.py").write_text(
        "from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def reset(self,*args,**kw): self.calls = 0\n"
        "    def act(self, obs):\n"
        "        self.calls += 1\n"
        "        return 0 if self.calls <= 4 else 21\n"
        "def create_bot(): return Entry()\n",
        encoding="utf-8",
    )
    replay_path = tmp_path / "current.replay.json"
    result = play_match(str(sub), str(invalid), replay_output_path=replay_path)
    full = json.loads(replay_path.read_text(encoding="utf-8"))
    assert len(full["actions"]) == 4 and all(pair[0] == 19 for pair in full["actions"])
    assert not result.p1_dq and result.p2_dq and result.winner == 1
    assert verify_replay(replay_path)["winner"] == result.winner
    compact = strip_replay_frames(full)
    assert compact["num_actions"] == 21
    assert expand_replay(compact)["frames"] == full["frames"]
    for key, value in (("kernel_sha256", "a" * 64),
                       ("ruleset_fingerprint", "b" * 64),
                       ("ruleset_id", "sports_v2"), ("num_actions", 19)):
        altered = dict(compact, **{key: value})
        with pytest.raises(ValueError, match="Historical compact replay"):
            expand_replay(altered)
    # Previously saved full frame streams remain viewable as historical evidence.
    old_full = dict(full, ruleset_id="sports_v2", kernel_sha256="a"*64)
    assert expand_replay(old_full)["frames"] == full["frames"]
