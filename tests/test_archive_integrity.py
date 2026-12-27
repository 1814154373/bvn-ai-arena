import json
import shutil

import pytest

from bvn_arena import TournamentRunner, default_data_dir, play_match
from bvn_arena.dashboard_server import ArenaHubService
from bvn_arena.replay import verify_replay


@pytest.fixture
def disqualified(tmp_path):
    folder = tmp_path / "disqualified"
    folder.mkdir()
    (folder / "bot.py").write_text(
        "from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs): return -1\ndef create_bot(): return Entry()\n",
        encoding="utf-8",
    )
    return str(folder)


def test_archive_verifies_selected_round_bytes(tmp_path, disqualified):
    shutil.copytree(default_data_dir(), tmp_path / "data")
    svc = ArenaHubService(tmp_path)
    cup = tmp_path / "results" / "integrity"
    result = TournamentRunner([disqualified, "builtin:L2"], fighters=("ichigo",), output_dir=cup).run()
    first, second = result["matches"][:2]
    request = {"archived": True, "tournament_id": "integrity", "match_index": 0,
               "replay_path": str(cup / first["replay_path"])}
    assert json.loads(svc.get_or_generate_replay(request))["seed"] == first["seed"]
    shutil.copyfile(cup / second["replay_path"], cup / first["replay_path"])
    with pytest.raises(ValueError, match="digest"):
        svc.get_or_generate_replay(request)


def test_verifier_checks_forfeit_side_and_no_damage_window(tmp_path, disqualified):
    path = tmp_path / "round.replay.json"
    play_match(disqualified, "builtin:L2", replay_output_path=path)
    replay = json.loads(path.read_text(encoding="utf-8"))
    assert replay["adjudication"]["p1_dq"] and not replay["adjudication"]["p2_dq"]
    reason = replay["stats"]["finish_reason"].replace("p1_dq(", "p2_dq(")
    replay["stats"]["finish_reason"] = replay["adjudication"]["reason"] = reason
    path.write_text(json.dumps(replay), encoding="utf-8")
    with pytest.raises(ValueError, match="forfeit"):
        verify_replay(path)

    replay["adjudication"].update(p1_dq=False, winner=0, reason="technical_abort_no_damage")
    replay["stats"].update(winner=0, finish_reason="technical_abort_no_damage")
    path.write_text(json.dumps(replay), encoding="utf-8")
    with pytest.raises(ValueError, match="no.damage"):
        verify_replay(path)


@pytest.mark.parametrize("series", [[], [{"winner": 1}]])
def test_operator_aborted_archive_has_no_champion(tmp_path, series):
    shutil.copytree(default_data_dir(), tmp_path / "data")
    cup = tmp_path / "results" / "partial"
    cup.mkdir(parents=True)
    (cup / "leaderboard.json").write_text(json.dumps({"status": "aborted", "series": series,
        "matches": [], "leaderboard": [{"bot": "first", "rank": 1, "score_rate": 100}]}), encoding="utf-8")
    summary = ArenaHubService(tmp_path).list_tournaments()["tournaments"][0]
    assert summary["champion"] == "未决"


def test_resume_and_merge_reject_conflicting_series_and_replay(tmp_path):
    cup = tmp_path / "cup"
    options = dict(bots=["builtin:VERY_HARD", "builtin:HELL"], fighters=("ichigo",),
                   isolated=False, replay_mode="compact", bootstrap=0)
    result = TournamentRunner(**options, output_dir=cup).run()
    checkpoint = cup / "checkpoint.jsonl"
    archive = cup / "leaderboard.json"
    original = checkpoint.read_bytes()
    lines = original.splitlines(keepends=True)
    for field, value in (("winner", 3), ("score", [2, 2]), ("rounds", 9)):
        bad = json.loads(lines[0])
        bad["series"][field] = value
        checkpoint.write_bytes(json.dumps(bad).encode() + b"\n" + b"".join(lines[1:]))
        with pytest.raises(ValueError, match="Invalid checkpoint"):
            TournamentRunner(**options, output_dir=cup, resume=True).run()
    checkpoint.write_bytes(original)
    saved = archive.read_bytes()
    for field, value in (("status", "aborted"), ("total_matches", -1)):
        archive.write_text(json.dumps(result | {field: value}), encoding="utf-8")
        with pytest.raises(ValueError, match="Incomplete"):
            TournamentRunner(**options, merge_from=cup).run()
    archive.write_bytes(saved)
    replay = cup / result["matches"][0]["replay_path"]
    replay.write_bytes(replay.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        TournamentRunner(**options, output_dir=cup, resume=True).run()
    with pytest.raises(ValueError, match="digest"):
        TournamentRunner(**options, merge_from=cup).run()


def test_replay_rejects_mixed_formats_and_impossible_decision_counts(tmp_path, disqualified):
    path = tmp_path / "round.replay.json"
    play_match(disqualified, "builtin:L2", replay_output_path=path)
    full = json.loads(path.read_text(encoding="utf-8"))
    assert verify_replay(path)["winner"] == 2
    for key, value in (("format_version", "future"), ("format_version", "bvn_replay_compact_v1"),
                       ("frames", None), ("actions", {})):
        path.write_text(json.dumps(full | {key: value}), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_replay(path)
    # An illegal return is a decision on the first unexecuted input.
    for side, field, value in (("p2", "decision_calls", 0), ("p1", "timeouts", 1)):
        data = json.loads(json.dumps(full))
        data["adjudication"][side][field] = value
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_replay(path)
