"""Loading an entrant is local work; disable ORT telemetry before opening the model."""
from pathlib import Path


def test_runtime_telemetry_disabled_before_first_inference_session(monkeypatch):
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
    model = Path(__file__).resolve().parents[1] / "submissions/sports_v2_reference/policy.onnx"
    OnnxPolicyBot(model)
    assert calls == ["off", "session"]
