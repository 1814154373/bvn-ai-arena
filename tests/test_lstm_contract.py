import numpy as np
import pytest

from bvn_arena import OnnxPolicyBot, SubprocessBotRunner


def test_lstm_carries_both_states_and_resets_at_round_start(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    def info(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    weights = {
        "W": np.full((1, 8, 84), 0.02, np.float32),
        "R": np.full((1, 8, 2), 0.03, np.float32),
        "B": np.full((1, 16), 0.10, np.float32),
        "projection": np.ones((2, 20), np.float32),
        "axis": np.array([0], np.int64),
    }
    nodes = [
        helper.make_node("Unsqueeze", ["obs", "axis"], ["seq"]),
        helper.make_node("LSTM", ["seq", "W", "R", "B", "", "h", "c"], ["", "h_out", "c_out"], hidden_size=2),
        helper.make_node("Flatten", ["h_out"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "projection"], ["logits"]),
    ]
    graph = helper.make_graph(nodes, "lstm-contract", [info("obs", [1, 84]), info("h", [1, 1, 2]),
        info("c", [1, 1, 2])], [info("logits", [1, 20]), info("h_out", [1, 1, 2]),
        info("c_out", [1, 1, 2])], [numpy_helper.from_array(v, k) for k, v in weights.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    path = tmp_path / "example.onnx"
    onnx.save(model, path)
    obs = np.ones(84, np.float32)
    mask = np.zeros(20, bool)
    mask[19] = True
    bot = OnnxPolicyBot(path, mask_invalid_actions=True)
    bot.reset("ichigo", "naruto", 0, 43)
    assert bot.act(obs, mask) == 19
    first = [state.copy() for state in bot._states]
    assert len(first) == 2 and all(np.any(state) for state in first)
    bot.act(obs, mask)
    assert all(np.any(before != after) for before, after in zip(first, bot._states))
    bot.reset("naruto", "ichigo", 1, 44)
    assert all(np.count_nonzero(state) == 0 for state in bot._states)
    bot.act(obs, mask)
    for expected, actual in zip(first, bot._states):
        np.testing.assert_array_equal(expected, actual)
    with SubprocessBotRunner(str(path), required_track="pure_rl") as runner:
        runner.reset("ichigo", "naruto", 0, 43)
        assert 0 <= runner.act(obs, mask) < 20
        assert not runner.disqualified and runner.latency.calls == 1
