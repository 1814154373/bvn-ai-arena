"""Focused tests for what the published archive actually tells competitors."""
import json
import shutil

import pytest

from bvn_arena import default_data_dir
from bvn_arena.dashboard_server import ArenaHubService


@pytest.fixture
def hub(tmp_path):
    shutil.copytree(default_data_dir(), tmp_path / "data")
    return ArenaHubService(tmp_path)


@pytest.mark.parametrize("status, decisions, names, rate", [
    ("aborted", [1], [], None), ("finished", [0, 0], [], None),
    ("finished", [1, 2], ["A", "B"], 100), ("finished", [], [], None),
])
def test_summary_uses_only_a_decided_champion(hub, status, decisions, names, rate):
    cup = hub.results_dir / "sample"
    cup.mkdir(parents=True)
    (cup / "leaderboard.json").write_text(json.dumps({
        "status": status, "series": [{"winner": x} for x in decisions], "matches": [],
        "leaderboard": [{"bot": b, "rank": 1, "score_rate": 100} for b in ("A", "B")]}))
    assert hub.get_tournament("sample")["champion_names"] == names
    row = hub.list_tournaments()["tournaments"][0]
    assert row["champion"] == ("、".join(names) if names else "未决")
    assert row["champion_score_rate"] == rate


def test_historical_ordered_leaderboard_and_compressed_standalone_discovery(hub):
    cup = hub.results_dir / "old"
    cup.mkdir(parents=True)
    (cup / "leaderboard.json").write_text(json.dumps({"leaderboard": [{"bot": "A", "win_rate": 75}]}))
    for name in ("old.replay.json", "new.replay.json.gz", "other.txt"):
        (hub.results_dir / name).touch()
    archive = hub.list_tournaments()
    assert (archive["tournaments"][0]["champion"], archive["tournaments"][0]["champion_score_rate"]) == ("A", 75)
    assert {r["name"] for r in archive["standalone_replays"]} == {"old.replay.json", "new.replay.json.gz"}
