"""Loading an entrant is local work; disable ORT telemetry before opening the model."""
from pathlib import Path


def test_runtime_telemetry_disabled_before_first_inference_session(monkeypatch, tmp_path):
    import onnxruntime as ort
    from bvn_arena.bot_api import OnnxPolicyBot

    calls = []
    real_off, real_session = ort.disable_telemetry_events, ort.InferenceSession

    def off():
        calls.append("off")
        return real_off()

    def session(*args, **kwargs):
        assert calls == ["off"]
        calls.append("session")
        return real_session(*args, **kwargs)

    monkeypatch.setattr(ort, "disable_telemetry_events", off)
    monkeypatch.setattr(ort, "InferenceSession", session)
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    w = numpy_helper.from_array(np.zeros((84, 21), dtype=np.float32), "w")
    graph = helper.make_graph([helper.make_node("MatMul", ["obs", "w"], ["logits"])], "smoke",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 84])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 21])], initializer=[w])
    model = tmp_path / "policy.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), model)
    OnnxPolicyBot(model)
    assert calls == ["off", "session"]
