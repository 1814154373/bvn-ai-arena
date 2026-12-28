import json
from pathlib import Path
import time

import pytest

from bvn_arena.dashboard_server import ArenaHubService
from bvn_arena.scoring import STRONG, rank_final_elo
from bvn_arena.seat_catalog import catalog


def test_elo_origin_unresolved_and_missing_links():
    data = [dict(bot=name) for name in (STRONG,"a","b","c")]
    games = [dict(p1_bot="a",p2_bot=STRONG,winner=1),
             dict(p1_bot=STRONG,p2_bot="c",winner=0),
             dict(p1_bot=STRONG,p2_bot="b",winner=1)]
    rank_final_elo(data, games)
    scores = {r["bot"]:r["elo"] for r in data}
    assert scores["a"] > scores[STRONG] == 0 > scores["b"]
    assert scores["c"] is None and data[-1]["rank"] is None
    again = [dict(bot=name) for name in scores]
    rank_final_elo(again, games[::-1])
    assert again == data
    with pytest.raises(ValueError):
        rank_final_elo([dict(bot="a")], [])


def test_running_seat_partial_line_and_closed_model(tmp_path):
    base = tmp_path/"results/seats"
    log = base/"ada/results/try/train_metrics.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"recent_wr":63,"total_env_steps":1024}\n{"recent_wr":')
    clock = base/"ada.clock.json"
    (base/"ada.id").touch()
    clock.write_text(json.dumps(dict(deadline=time.time()+100, end_tick=time.monotonic()+100)))
    run, = catalog(tmp_path,tmp_path/"data")
    assert not run["ready"] and run["history"][0]["curve"] == [dict(env_steps=1024,p1_win_rate=63)]
    clock.write_text(json.dumps(dict(deadline=1, end_tick=1)))
    run, = catalog(tmp_path,tmp_path/"data")
    assert not run["ready"] and not run["left"]


def test_nested_archive_and_resume_guard(tmp_path):
    service = ArenaHubService(Path(__file__).resolve().parents[1])
    service.root=tmp_path
    service.results_dir=tmp_path/"results"
    folder=service.results_dir/"cup_1/_matches"
    folder.mkdir(parents=True)
    (folder/"leaderboard.json").write_text(json.dumps(dict(series=[], matches=[dict(replay_path="a.replay.json")])))
    assert service.get_tournament("cup_1")["matches"][0]["replay_path"]=="results/cup_1/_matches/a.replay.json"
    with pytest.raises(ValueError):
        service.start_tournament_job(dict(name="../cup_1",resume=True))
    with pytest.raises(ValueError):
        service.start_tournament_job(dict(track="league",bots=["builtin:HELL","builtin:VERY_HARD"]))
