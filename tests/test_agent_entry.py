"""Regression tests for candidate selection and entrant admission."""
import importlib.util
import json
from pathlib import Path

import pytest
from bvn_arena import cli
from bvn_arena.bot_api import load_bot_from_spec


def test_quick_evaluation_mirrors_public_maps_and_counts_unresolved(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "starter_kit/eval_candidate.py"
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def game(a, b, f1, f2, side, seed, carry, mid):
        calls.append((mid, f1, f2, side, seed, carry))
        return (1 if mid == "seireitei" else -1), 1, 0, 0, (11, 22)

    monkeypatch.setattr(module, "play_game", game)
    report = module.eval_bo3("builtin:L2", ["builtin:HELL"], [1])["opponents"]["builtin:HELL"]
    assert (report["series"], report["series_unresolved"], report["series_win_rate"]) == (64, 32, 50)
    starts = {(m, a, b, side): seed for m, a, b, side, seed, c in calls if c == (None, None)}
    assert len(starts) == 64
    for (m, a, b, side), seed in starts.items():
        assert starts[m, b, a, 1-side] == starts[m, a, b, 1-side] == seed
        if m == "seireitei":
            assert (m, a, b, 1-side, seed + 1, (11, 22)) in calls


def test_selection_uses_all_series():
    data = {"series": [dict(p1_bot=a, p2_bot=b, winner=w)
                       for a, b, w in [("A", "B", 1), ("B", "A", 0), ("C", "A", 2)]]}
    assert cli._series_scores(data, "A") == {"B": 50, "C": 100}


def test_stale_benchmark_and_malformed_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "submissions/strong_rl_benchmark"
    folder.mkdir(parents=True)
    (folder / "policy.onnx").touch()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(dict(type="onnx", model_path="policy.onnx", deterministic="false")))
    assert cli._strong_benchmark_spec() is None
    with pytest.raises(ValueError, match="JSON boolean"):
        load_bot_from_spec(str(folder))
    manifest.write_text('{"num_actions":20}')
    bot = folder / "bot.py"
    bot.write_text("raise RuntimeError")
    with pytest.raises(ValueError, match="Historical"):
        load_bot_from_spec(str(bot))


def test_validate_covers_cartesian_product(monkeypatch):
    visited = set()
    original = cli.BvnDualEnv

    def observe(p1, p2, **kwargs):
        visited.add((p1, p2, kwargs["map_id"]))
        return original(p1, p2, **kwargs)

    monkeypatch.setattr(cli, "BvnDualEnv", observe)
    from argparse import Namespace
    cli.cmd_validate(Namespace(bot="builtin:L2", track="open", timeout_ms=250))
    assert len(visited) == 16
