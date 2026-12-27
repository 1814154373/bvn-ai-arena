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
        "leaderboard": [{"bot": b, "rank": 1, "score_rate": 100} for b in ("A", "B")]}), encoding="utf-8")
    assert hub.get_tournament("sample")["champion_names"] == names
    row = hub.list_tournaments()["tournaments"][0]
    assert row["champion"] == ("、".join(names) if names else "未决")
    assert row["champion_score_rate"] == rate


def test_historical_ordered_leaderboard_and_compressed_standalone_discovery(hub):
    cup = hub.results_dir / "old"
    cup.mkdir(parents=True)
    (cup / "leaderboard.json").write_text(json.dumps({"leaderboard": [{"bot": "A", "win_rate": 75}]}), encoding="utf-8")
    for name in ("old.replay.json", "new.replay.json.gz", "other.txt"):
        (hub.results_dir / name).touch()
    archive = hub.list_tournaments()
    assert (archive["tournaments"][0]["champion"], archive["tournaments"][0]["champion_score_rate"]) == ("A", 75)
    assert {r["name"] for r in archive["standalone_replays"]} == {"old.replay.json", "new.replay.json.gz"}


def test_dashboard_api_validation_and_posix_paths(hub):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    from bvn_arena.dashboard_server import make_handler

    cup = hub.results_dir / "existing"
    cup.mkdir(parents=True)
    (cup / "leaderboard.json").write_text(json.dumps({
        "status": "finished",
        "series": [{"winner": 1}],
        "matches": [{"p1_bot": "A", "p2_bot": "B", "p1_fighter": "ichigo", "p2_fighter": "naruto",
                     "winner": 1, "finish_reason": "ko", "replay_path": "replays/s1-r1.replay.json.gz"}],
        "leaderboard": [{"bot": "A", "rank": 1, "score_rate": 100}],
    }), encoding="utf-8")
    norm = hub.get_tournament("existing")
    assert norm["matches"][0]["replay_path"] == "results/existing/replays/s1-r1.replay.json.gz"
    with pytest.raises(FileNotFoundError):
        hub.get_tournament("../existing")
    with pytest.raises(ValueError, match="empty"):
        hub.start_tournament_job({"name": "existing", "bots": ["builtin:L2", "builtin:L3"]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/api/tournament/status/nonexistent", timeout=5)
        assert exc.value.code == 404
        req = urllib.request.Request(
            f"{base}/api/tournament/run",
            data=b"[]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc2:
            urllib.request.urlopen(req, timeout=5)
        assert exc2.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)
