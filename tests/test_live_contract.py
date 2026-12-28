import shutil
import time

import pytest

from bvn_arena import default_data_dir
from bvn_arena.dashboard_server import ArenaHubService


def live(tmp_path):
    shutil.copytree(default_data_dir(), tmp_path / "data")
    service = ArenaHubService(tmp_path)
    service.rules = dict(service.rules, stall_watchdog_frames=3)
    started = service.start_play_session({"p2_spec": "builtin:L1_SPAM_ATTACK"})
    sid = started["session_id"]
    session = service._play_sessions[sid]
    session["start_after"] = time.monotonic() - 1
    session["accepts_mask"] = False
    return service, session, {"session_id": sid, "steps": 2, "action": 0}


def test_no_damage_stops_on_exact_frame_without_awarding_a_lead(tmp_path):
    service, session, request = live(tmp_path)
    session["bot"].act = lambda obs: 0
    session["series_score"] = [1, 0]
    session["round_number"] = 2
    assert not service.step_play_session(request)["done"]
    final = service.step_play_session(request)
    assert final["series_score"] == [1, 0]
    assert final["series_done"] and final["series_winner"] == final["round_winner"] == 0
    assert [f["frame"] for f in final["frames"]] == [3]
    assert final["stats"]["finish_reason"] == final["replay"]["stats"]["finish_reason"] == "technical_abort_no_damage"


@pytest.mark.parametrize("invalid", [True, 1.5, -1, 21])
def test_live_rejects_invalid_ai_output(tmp_path, invalid):
    service, session, request = live(tmp_path)
    session["bot"].act = lambda obs: invalid
    with pytest.raises(ValueError, match="Invalid live AI action"):
        service.step_play_session(request)
    assert request["session_id"] not in service._play_sessions
