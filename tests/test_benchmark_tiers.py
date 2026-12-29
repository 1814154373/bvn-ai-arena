"""Exercise the real public reference releases with a disposable season registry."""
import importlib.util
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest

from bvn_arena import benchmarks as tiers
from bvn_arena import event_registry as events
from bvn_arena.dashboard_server import ArenaHubService

PROJECT = Path(__file__).resolve().parents[1]


def install(root, role, source):
    dest = root / "submissions" / role
    dest.mkdir(exist_ok=True, parents=True)
    for file in events.MODEL_FILES:
        shutil.copyfile(PROJECT / "submissions" / source / file, dest / file)
    if source != role:
        manifest = dest / "manifest.json"
        data = json.loads(manifest.read_text("utf8"))
        data["name"] = role
        manifest.write_text(json.dumps(data), encoding="utf8")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "_runtime_signature", lambda root: {"kernel_binary": "test"})
    shutil.copytree(PROJECT / "data", tmp_path / "data")
    seats = tmp_path / "results/seats"
    seats.mkdir(parents=True)
    with ZipFile(seats / "kit.zip", "w") as old:
        old.writestr("starter_kit/AGENT_PROMPT_TEMPLATE.md", "legacy")
        old.writestr("starter_kit/SPEC.md", "legacy")
    install(tmp_path, tiers.STRONG, tiers.MEDIUM)
    events.initialize(tmp_path)
    events.mutate(tmp_path, "create", "S2")
    install(tmp_path, tiers.STRONG, tiers.STRONG)
    install(tmp_path, tiers.MEDIUM, tiers.MEDIUM)
    return tmp_path


def package(root):
    spec = importlib.util.spec_from_file_location("pack", PROJECT / "scripts/package_training_kit.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    kit = root / "results/seats/session-kit.zip"
    pack.package(kit)
    with ZipFile(kit) as archive:
        prompt = archive.read("starter_kit/AGENT_PROMPT_TEMPLATE.md").decode()
        assert all(b.spec in prompt for b in tiers.CURRENT)
        assert "builtin:VERY_HARD" not in prompt
        assert not any(name.endswith(".onnx") for name in archive.namelist())


def test_season_lineup_and_frozen_practice(home):
    package(home)
    prior = events.resolve_event(home, "S2")
    events.mutate(home, "create", "S3")
    current = events.resolve_event(home)
    hub = ArenaHubService(home)
    assert prior == events.resolve_event(home, "S2")
    assert current["medium_benchmark"]["policy.onnx"] == prior["strong_benchmark"]["policy.onnx"]
    assert current["strong_benchmark"]["policy.onnx"] != prior["strong_benchmark"]["policy.onnx"]
    for event, lineup in ((prior, tiers.LEGACY), (current, tiers.CURRENT)):
        bots = hub.list_bots(event["event_id"])
        assert bots["benchmarks_ready"]
        assert {b["spec"]: b["benchmark_tier"] for b in bots["builtins"] + bots["submissions"]} == {
            b.spec: b.tier for b in lineup
        }
        for b in lineup:
            if b.learned:
                src, label = hub._practice_spec(b.spec, event)
                assert Path(src) == events.assert_assets(home, event) / b.name
                assert label == b.spec
    with pytest.raises(ValueError):
        hub._practice_spec("submissions/" + tiers.MEDIUM, prior)
    for name in (tiers.MEDIUM, tiers.STRONG):
        (home / "submissions" / name / "policy.onnx").write_bytes(b"future replacement")
        with pytest.raises(ValueError):
            events.reserve_entrant(home, name, "dsh")
    frozen = events.assert_assets(home, current)
    (frozen / tiers.MEDIUM / "policy.onnx").write_bytes(b"modified")
    with pytest.raises(ValueError, match=tiers.MEDIUM):
        events.assert_assets(home, current)
    assert any(tiers.MEDIUM in err for err in hub.preflight("S3")["errors"])
    assert not hub.list_bots("S3")["benchmarks_ready"]
    events.assert_assets(home, prior)


def test_invalid_tiers_cannot_start_season(home):
    with pytest.raises(ValueError, match="session-kit"):
        events.mutate(home, "create", "S3")
    package(home)
    install(home, tiers.MEDIUM, tiers.STRONG)
    with pytest.raises(ValueError, match="相同权重"):
        events.mutate(home, "create", "S3")
    (home / "submissions" / tiers.MEDIUM / "manifest.json").unlink()
    with pytest.raises(ValueError):
        events.mutate(home, "create", "S3")
    assert events.resolve_event(home)["event_id"] == "S2"
    assert not (home / "results/events/S3").exists()


def test_league_requires_correct_reference_models_and_zero(home):
    package(home)
    events.mutate(home, "create", "S3")
    event = events.reserve_entrant(home, "agent", "dsh")
    events.set_entrant_state(home, "agent", "created")
    (home / "results/seats/agent.clock.json").write_text(json.dumps(dict(deadline=1, end_tick=1)))
    for model in tiers.frozen_models(event).values():
        with pytest.raises(ValueError, match="权重重复"):
            events.bind_run(home, "S3", "final", ["agent"], {"agent": model})
    events.bind_run(home, "S3", "final", ["agent"], {"agent": {"policy.onnx": "own model"}})
    folder = home / "results/final"
    folder.mkdir()
    (folder / "matches.jsonl.gz").write_bytes(b"matches")
    board = dict(status="finished", event_id="S3", rating_system="elo", elo_anchor=tiers.STRONG)

    def finish(refs, zero=0):
        board["entrants"] = [dict(name="agent", spec="seat:agent")] + [
            dict(name=b.name, spec=b.spec) for b in refs]
        board["leaderboard"] = [dict(bot=x["name"], elo=zero if x["name"] == tiers.STRONG else 15)
                                for x in board["entrants"]]
        (folder / "leaderboard.json").write_text(json.dumps(board))
        events.finish_run(home, "S3", "final")

    with pytest.raises(ValueError, match="三档基准"):
        finish(tiers.LEGACY)
    with pytest.raises(ValueError, match="零点"):
        finish(tiers.CURRENT, 12)
    board["elo_anchor"] = tiers.MEDIUM
    with pytest.raises(ValueError, match="零点"):
        finish(tiers.CURRENT)
    board["elo_anchor"] = tiers.STRONG
    finish(tiers.CURRENT)
    assert events.validate_board(home, "final")
