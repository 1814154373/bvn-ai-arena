"""Only synthetic receipts are modified here."""
import json

import pytest
from bvn_arena import BudgetedVecEnv
from bvn_arena.budget import verify_training_receipt


@pytest.mark.parametrize("change", [
    {"ruleset_id": "sports_v1"}, {"num_actions": 19}, {"num_actions": True}, {"seed": None}, {"num_envs": False},
    {"maps": ["snowfield"]}, {"maps": []}, {"maps": ["seireitei", "seireitei"]},
    {"total_env_steps": 3}, {"total_episodes": 1}, {"p1_wins": -1, "p2_wins": 1},
])
def test_reject_inconsistent_environment_record(tmp_path, change):
    model = tmp_path / "policy.onnx"
    model.write_bytes(b"receipt-only unit fixture")
    env = BudgetedVecEnv(num_envs=2, base_seed=35)
    env.reset_all()
    env.step_batch([0, 0], [0, 0])
    record = env.build_receipt("test", model)
    path = tmp_path / "training_receipt.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert verify_training_receipt(str(model))["total_env_steps"] == 2
    path.write_text(json.dumps(dict(record, **change)), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_training_receipt(str(model))


def test_hidden_maps_are_not_available_to_budgeted_training():
    with pytest.raises(ValueError, match="public maps"):
        BudgetedVecEnv(num_envs=2, map_ids=["seireitei", "snowfield"])
