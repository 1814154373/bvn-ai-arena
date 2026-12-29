import json

import pytest

from bvn_arena.seat_catalog import telemetry
from bvn_arena.season_review import input_summary, review
from bvn_arena.training_insights import evaluation, training
from bvn_arena.constants import PUBLIC_MAPS, HIDDEN_MAPS, ROSTER
from starter_kit import eval_candidate as candidate


def test_review_keeps_rounds_separate_from_completed_bo3():
    def series(i, winner, mid, reason):
        return dict(series_id=i, p1_bot="A", p2_bot="B", winner=winner, rounds=3,
                    score=[2, 0] if winner else [1, 1], map_id=mid,
                    p1_fighter="ichigo", p2_fighter="naruto", finish_reason=reason)
    def game(i, reason):
        return dict(series_id=i, finish_reason=reason, p1_bot="A", p2_bot="B",
                    total_frames=560, p1_damage_dealt=1120, match_index=i+9, replay_path="fixture",
                    winner=1 if reason=="ko" else 0, p1_hp=4)
    board = dict(leaderboard=[dict(bot="A"), dict(bot="B")],
                 matches=[game(1,"double_ko"),game(1,"ko"),game(2,"double_ko"),
                          game(3,"technical_abort_no_damage")],
                 series=[series(1,1,PUBLIC_MAPS[0],"series_won"),
                         series(2,0,HIDDEN_MAPS[0],"unresolved"),
                         series(3,0,HIDDEN_MAPS[0],"technical_abort_no_damage")])
    v = review(board)
    assert v["rounds"]["double_ko"] == 2
    assert v["causes"] == {"stall":1, "double_ko_limit":1}
    assert v["pairs"][0]["a"] == 1
    mixed = next(m for m in v["matchups"] if m["group"] == "mixed")
    assert mixed["series"] == 3 and mixed["unresolved"] == 2
    assert mixed["sample"] == 11  # the earlier double KO was in a decided series
    assert next(m for m in v["matchups"] if m["group"] == "unknown")["rounds"] == 4
    a = v["players"][0]
    assert a["scores"]["fighter/ichigo"]["n"] == 3
    assert a["scores"]["held_out"]["unresolved"] == 2
    assert a["scores"]["public"]["win"] == 1
    assert a["omission"] == [0,100]
    assert v["examples"]["closest"]["match_index"] == 10
    assert review({"series":[]}) == {}
    assert review(dict(board, series=[*board["series"], {"winner": 1}])) == {}

    for game_or_series in board["series"] + board["matches"]:
        game_or_series.update(p1_fighter="uryuu", p2_fighter="uryuu")
    mirror, = review(board)["matchups"]
    assert mirror["group"] == "uryuu" and mirror["rounds"] == 4
    assert mirror["double_ko"] == 2 and mirror["double_ko_limit"] == mirror["stall"] == 1


def test_request_counts_do_not_imply_contact_or_merge_same_names():
    match = dict(replay_path="fixture", replay_sha256="a", p1_bot="X#1",p2_bot="X#2",
                 p1_fighter="ichigo",p2_fighter="naruto",total_frames=3)
    replay = dict(actions=[[5,3],[5,3],[0,0]],p1={"fighter_id":"ichigo"},p2={"fighter_id":"naruto"})
    d = input_summary([match,{}], lambda _:replay)
    assert d["games"] == d["skipped"] == 1
    assert d["rows"][0]["guard"] == 2 and d["rows"][0]["blocks"] == 0
    assert d["rows"][1]["jump"] == 2
    replay["actions"].pop()
    with pytest.raises(ValueError):
        input_summary([match], lambda _:replay)


def test_segment_stats_count_undecided_and_skip_missing_roles():
    rows = {f"{f}/ichigo/m/self":dict(wins=i, losses=3-i, unresolved=1, games=4, max_gap=3600, stalls=1)
            for i,f in enumerate(ROSTER)}
    data = training(dict(breakdown=rows))
    assert data["macro"] == 37.5 and data["gap"] == 75
    assert data["weakest"] == [ROSTER[0]]
    assert data["maps"]["m"]["max_gap"] == 3600 and data["maps"]["m"]["stalls"] == 4
    assert data["opponents"]["self"]["self_games"] == 16
    rows.popitem()
    assert "macro" not in training(dict(breakdown=rows))
    assert not training({"breakdown":{"x":None}})


def test_telemetry_tracks_branches_and_deduplicates_exports(tmp_path):
    def rec(key,parent,steps):
        return dict(total_env_steps=steps, wall_seconds=steps/10,total_episodes=steps//2,
                    meta=dict(policy_pt_sha256=key*64, init_checkpoint_sha256=parent*64 if parent else None,
                              completed_updates=1,training_args=dict(artifacts_dir="results/"+key)))
    results = tmp_path/"results"
    final=rec("c","a",20)
    for n,r in [("base",rec("a",None,30)),("rejected",rec("b","a",10)),("final",final),("sample",final)]:
        path=results/"candidates"/n
        path.mkdir(parents=True)
        (path/"training_receipt.json").write_text(json.dumps(r))
    (results/"diagnostics.json").write_text('{"diagnostics":true,"opponents":null}')
    t=telemetry(tmp_path,final)
    assert t["branches"]["observed"]["steps"] == 60
    assert t["branches"]["inherited"]["steps"] == t["steps"] == 50
    assert [r["inherited"] for r in t["branches"]["rows"]] == [True,True,False]
    assert t["episodes"] == 25 and t["updates"] == 2 and t["diagnostics"] == {}
    assert not telemetry(tmp_path,rec("e","f",5))["branches"]["complete"]


def test_paired_mirror_same_fixtures_and_partial_reports(monkeypatch,tmp_path):
    class Fake:
        deterministic=True
        name="demo"
    calls=[]
    monkeypatch.setattr(candidate,"OnnxPolicyBot",Fake)
    monkeypatch.setattr(candidate,"load_bot_from_spec",lambda _:Fake())
    monkeypatch.setattr(candidate,"SandboxedBotWrapper",lambda bot,timeout_ms:bot)
    def game(a,b,us,them,side,seed,carry,mid,trace):
        assert us == them and b.deterministic
        calls.append((a.deterministic,us,side,seed,mid))
        trace.update(reason="double_ko" if a.deterministic else "ko",repeat=3,clashes=2,no_damage=110)
        return (0 if a.deterministic else 1),111,0,0,(0,0)
    monkeypatch.setattr(candidate,"play_game",game)
    out=tmp_path/"report.json"
    monkeypatch.setattr("sys.argv",["eval","--bot","stub","--opponents","self","--seeds","1",
                                   "--mirror","--compare-modes","--out",str(out)])
    candidate.main()
    data = json.loads(out.read_text("utf8"))
    fixed, sample = data["comparisons"]
    fixtures=lambda r:[(x["us"],x["first_side"],x["map"],x["seed"]) for x in r["opponents"]["stub"]["series_rows"]]
    assert fixtures(fixed)==fixtures(sample) and len(fixtures(fixed))==16
    d=evaluation(data)
    assert len(calls)==80 and len(d["rows"])==8 and d["complete"]
    assert d["rows"][0]["unresolved"]==4 and d["rows"][0]["double_ko"]==12
    assert d["rows"][4]["wins"]==4 and d["rows"][4]["mode"]=="sample"
    data["complete"]=False
    assert not evaluation(data)["complete"]
    with pytest.raises(ValueError):
        candidate.eval_bo3("test",["self"],[1,1])
