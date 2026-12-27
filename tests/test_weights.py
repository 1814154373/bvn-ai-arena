def test_unbound_onnx_external_weights(tmp_path, monkeypatch):
    import numpy as np
    import onnx
    import pytest
    from onnx import TensorProto, helper, numpy_helper
    from bvn_arena.bot_api import OnnxPolicyBot

    weights = numpy_helper.from_array(np.eye(84, 19, dtype=np.float32), name="weights")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "weights"], ["logits"])], "external",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 84])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 19])],
        initializer=[weights],
    )
    path = tmp_path / "policy.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
              path, save_as_external_data=True, location="weights.bin", size_threshold=0)
    assert (tmp_path / "weights.bin").is_file()

    # Must fail cleanly with ValueError from any CWD (including non-ASCII Windows paths).
    with pytest.raises(ValueError, match="external|External"):
        OnnxPolicyBot(path)

    # Must ALSO reject external weights even when weights.bin resides directly in CWD.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="external|External"):
        OnnxPolicyBot(path)
