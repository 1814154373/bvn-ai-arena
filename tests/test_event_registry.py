"""Season ownership / roster / immutable artifact checks; never uses live seats or training."""
import importlib.util
import json
import shutil
import time
import threading
from pathlib import Path
from zipfile import ZipFile
from types import SimpleNamespace

import pytest

from bvn_arena import event_registry as events
from bvn_arena import budget
from bvn_arena import dashboard_server


@pytest.fixture
def home(tmp_path,monkeypatch):
    root=tmp_path
    seats=root/"results"/"seats"
    seats.mkdir(parents=True)
    with ZipFile(seats/"kit.zip","w") as f:
        f.writestr("starter_kit/AGENT_PROMPT_TEMPLATE.md","S1 prompt")
        f.writestr("starter_kit/SPEC.md","spec")
    with ZipFile(seats/"session-kit.zip","w") as f:
        f.writestr("starter_kit/AGENT_PROMPT_TEMPLATE.md","S1 prompt")
        f.writestr("starter_kit/SPEC.md","spec")
    strong=root/"submissions"/events.STRONG
    strong.mkdir(parents=True)
    for name in events.MODEL_FILES:
        (strong/name).write_text(name)
    signature=dict(ruleset="sports_v5",ruleset_fingerprint="rules",kernel_sha256="kernel",
                   organizer_data_sha256="data",scripted_baseline_sha256="script",bot_interface_sha256="api")
    monkeypatch.setattr(events,"_data_signature",lambda *a,**k:signature.copy())
    monkeypatch.setattr(events,"_runtime_signature",lambda root:{"kernel_binary":"bin","source":"script"})
    monkeypatch.setattr(budget,"verify_training_receipt",lambda *a,**k:{})
    events.initialize(root)
    return root


def test_registry_separate_and_assets_immutable(home):
    first=events.resolve_event(home)
    events.reserve_entrant(home,"dsh_first","dsh")
    events.set_entrant_state(home,"dsh_first","created")
    events.mutate(home,"label","S1",seat_id="dsh_first",model_label="Agent A")
    # Explicit source mutation must not alter an existing season's public pack or strong baseline.
    frozen=events.assert_assets(home,events.resolve_event(home,"S1"))
    old_kit=(frozen/"kit.zip").read_bytes()
    old_model=(frozen/events.STRONG/"policy.onnx").read_bytes()
    with ZipFile(home/"results"/"seats"/"session-kit.zip","w") as f:
        f.writestr("starter_kit/AGENT_PROMPT_TEMPLATE.md","future")
        f.writestr("starter_kit/SPEC.md","spec")
    (home/"submissions"/events.STRONG/"policy.onnx").write_bytes(b"updated")
    second=events.mutate(home,"create","S2")["events"]["S2"]
    assert second["kit_sha256"]!=first["kit_sha256"]
    assert events.resolve_event(home)["event_id"]=="S2"
    assert events.find_entrant(home,"dsh_first")[0]["event_id"]=="S1"
    events.reserve_entrant(home,"dsh_second","dsh")
    assert events.find_entrant(home,"dsh_second")[0]["event_id"]=="S2"
    assert (frozen/"kit.zip").read_bytes()==old_kit
    assert (frozen/events.STRONG/"policy.onnx").read_bytes()==old_model
    assert events.resolve_event(home,"S2")["entrants"].keys()=={"dsh_second"}
    with pytest.raises(ValueError):events.reserve_entrant(home,"dsh_first","dsh")
    with pytest.raises(ValueError):events.mutate(home,"create","S4")
    events.mutate(home,"close","S1")
    with pytest.raises(ValueError):events.mutate(home,"activate","S1")
    (frozen/"kit.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError):events.assert_assets(home,events.resolve_event(home,"S1"))


def submitted(root,name,harness,event_id):
    assert events.resolve_event(root)["event_id"]==event_id
    events.reserve_entrant(root,name,harness)
    events.set_entrant_state(root,name,"created")
    base=root/"results"/"seats"
    (base/(name+".id")).touch()
    (base/(name+".clock.json")).write_text(json.dumps(dict(deadline=1,end_tick=1)))
    folder=base/name/"submissions"/name
    folder.mkdir(parents=True)
    for n in events.MODEL_FILES:
        (folder/n).write_text(name+n)
    return folder


def test_season_roster_rejects_previous_and_freezes(home):
    a=submitted(home,"old_dsh","dsh","S1")
    events.mutate(home,"create","S2")
    b=submitted(home,"new_dsh","dsh","S2")
    c=submitted(home,"new_ag","antigravity","S2")
    with pytest.raises(ValueError):
        events.bind_run(home,"S2","bad",["old_dsh","new_ag"],{"old_dsh":events._model_hashes(a),"new_ag":events._model_hashes(c)})
    events.bind_run(home,"S2","s2_cup",["new_dsh","new_ag"],{"new_dsh":events._model_hashes(b),"new_ag":events._model_hashes(c)})
    assert events.event_of_run(home,"s2_cup")=="S2"
    assert events.resolve_event(home,"S2")["registration"]=="sealed"
    with pytest.raises(ValueError):events.reserve_entrant(home,"late","codex")
    with pytest.raises(ValueError):events.bind_run(home,"S2","repeat",["new_dsh"],{"new_dsh":events._model_hashes(b)})
    assert not events.resolve_event(home,"S1")["runs"]


def test_dashboard_auto_roster_and_filter(home,monkeypatch):
    a=submitted(home,"old_dsh","dsh","S1")
    events.mutate(home,"create","S2")
    b=submitted(home,"new_dsh","dsh","S2")
    c=submitted(home,"new_ag","antigravity","S2")
    project=Path(__file__).resolve().parents[1]
    service=dashboard_server.ArenaHubService(project)
    service.root=home;service.results_dir=home/"results";service.submissions_dir=home/"submissions"
    service.data_dir=project/"data"
    def cat(root,data,event_id=None):
        assert event_id=="S2"
        return [dict(name=n,status="已交卷",league_eligible=True) for n in ("new_dsh","new_ag")]
    monkeypatch.setattr(dashboard_server,"catalog",cat)
    monkeypatch.setattr(dashboard_server,"verify_training_receipt",lambda *a,**k:{})
    pairs={"old_dsh":a,"new_dsh":b,"new_ag":c}
    def resolve(spec):
        return (str(pairs[spec[5:]]),spec) if spec.startswith("seat:") else (spec,spec)
    monkeypatch.setattr(service,"_resolve_spec_pair",resolve)
    class FakeThread:
        def __init__(self,target,daemon):pass
        def start(self):pass
    monkeypatch.setattr(dashboard_server.threading,"Thread",FakeThread)
    with pytest.raises(ValueError):
        service.start_tournament_job(dict(track="league",event_id="S2",bots=["seat:old_dsh"]))
    with pytest.raises(ValueError):
        service.start_tournament_job(dict(track="league",event_id="S2",bots=["seat:new_ag"]))
    job=service.start_tournament_job(dict(track="league",event_id="S2",name="actual_test"))
    assert job["event_id"]=="S2"
    run=events.resolve_event(home,"S2")["runs"]["actual_test"]
    assert run["roster"]==["new_ag","new_dsh"]
    assert events.event_of_run(home,"actual_test")=="S2"


def test_windows_token_season_stable(home,monkeypatch):
    import os
    if os.name!="nt":pytest.skip("MCP seat launcher requires Windows")
    script=Path(__file__).resolve().parents[1]/"scripts/seat.py"
    spec=importlib.util.spec_from_file_location("test_season_seat",script)
    seat=importlib.util.module_from_spec(spec);spec.loader.exec_module(seat)
    base=home/"results"/"seats"
    monkeypatch.setattr(seat,"ROOT",base)
    monkeypatch.setattr(seat,"CLOCK_DIR",base)
    def fake_prepare(name,session):
        assert session
        e=events.season_assets(home,name)
        shutil.copyfile(e/"kit.zip",base/(name+".kit.zip"))
        shutil.copytree(e/events.STRONG,base/name/"submissions"/events.STRONG)
        (base/(name+".id")).touch()
    monkeypatch.setattr(seat,"prepare",fake_prepare)
    rep=seat.dispatch("dsh","BVN_NEW",True)["content"][0]["text"]
    n1=rep.split()[0];tok1=rep.splitlines()[1]
    assert events.find_entrant(home,n1)[0]["event_id"]=="S1"
    assert "S1" in rep and seat.clock(n1) is None
    with ZipFile(base/"session-kit.zip","w") as f:
        f.writestr("starter_kit/AGENT_PROMPT_TEMPLATE.md","S2 prompt")
        f.writestr("starter_kit/SPEC.md","spec")
    events.mutate(home,"create","S2")
    rep=seat.dispatch("dsh","BVN_NEW",True)["content"][0]["text"]
    n2=rep.split()[0];tok2=rep.splitlines()[1]
    assert n1!=n2 and "S2" in rep
    assert "S1" in seat.dispatch("dsh",tok1+"\nBVN_CLOCK",True)["content"][0]["text"]
    assert "S2" in seat.dispatch("dsh",tok2+"\nBVN_CLOCK",True)["content"][0]["text"]
    assert seat.dispatch("codex",tok1+"\nBVN_CLOCK",True)["isError"]
    assert seat.clock(n1) is None and seat.clock(n2) is None
    assert "S1 prompt" in seat.dispatch("dsh",tok1+"\nBVN_RULES",True)["content"][0]["text"]
    assert "S2 prompt" in seat.dispatch("dsh",tok2+"\nBVN_RULES",True)["content"][0]["text"]
    rep=seat.dispatch("other","BVN_NEW",True)["content"][0]["text"]
    n3=rep.split()[0];tok3=rep.splitlines()[1]
    with pytest.raises(ValueError):seat.dispatch("other",tok3+"\nBVN_RULES",True)
    assert not seat.clock(n3)


def test_unregistered_and_sealed_cannot_start(home,monkeypatch):
    import os
    if os.name!="nt":pytest.skip("Windows seat launcher")
    spec=importlib.util.spec_from_file_location("season_clock_guard",Path(__file__).resolve().parents[1]/"scripts/seat.py")
    seat=importlib.util.module_from_spec(spec);spec.loader.exec_module(seat)
    base=home/"results"/"seats"
    monkeypatch.setattr(seat,"ROOT",base);monkeypatch.setattr(seat,"CLOCK_DIR",base)
    (base/"legacy.id").touch()
    with pytest.raises(ValueError):seat.clock("legacy",True)
    events.reserve_entrant(home,"sealed_seat","dsh");events.set_entrant_state(home,"sealed_seat","created")
    (base/"sealed_seat.id").touch()
    events.mutate(home,"close","S1")
    with pytest.raises(ValueError):seat.clock("sealed_seat",True)
    assert seat.clock("sealed_seat") is None and seat.clock("legacy") is None


def test_finalization_is_required_and_tamper_detected(home):
    own=submitted(home,"model_a","dsh","S1")
    run="event_final"
    events.bind_run(home,"S1",run,["model_a"],{"model_a":events._model_hashes(own)},request={"name":run,"event_id":"S1"})
    folder=home/"results"/run;folder.mkdir()
    board=folder/"leaderboard.json"
    (folder/"matches.jsonl.gz").write_bytes(b"archived matches")
    board.write_text(json.dumps(dict(status="finished",event_id="S1",entrants=[{"name":n} for n in
        ("model_a","COM_VeryHard","COM_Hell",events.STRONG)],leaderboard=[])))
    # A crash between writing the ranking and confirming its registry hash isn't a finalized event.
    assert not events.summary(home)["comparison"]["events"]
    with pytest.raises(ValueError):events.validate_board(home,run)
    assert events.run_record(home,run)["request"]["event_id"]=="S1"
    events.finish_run(home,"S1",run)
    assert events.run_record(home,run)["status"]=="finished"
    assert events.validate_board(home,run)
    assert len(events.summary(home)["comparison"]["events"])==1
    assert events.summary(home)["events"][0]["phase"]=="已结束"
    events.mutate(home,"archive","S1")
    assert events.summary(home)["events"][0]["phase"]=="已归档"
    (folder/"matches.jsonl.gz").write_bytes(b"tampered matches")
    with pytest.raises(ValueError):events.validate_board(home,run)
    with pytest.raises(ValueError):events.finish_run(home,"S1",run)
    assert not events.summary(home)["comparison"]["events"]
    board.write_text("{}")
    with pytest.raises(ValueError):events.validate_board(home,run)


def test_seal_with_unstarted_withdraws_and_allows_official_roster(home):
    eligible=submitted(home,"completed","dsh","S1")
    e=events.reserve_entrant(home,"never_started","codex")
    events.set_entrant_state(home,"never_started","created")
    base=home/"results"/"seats"
    (base/"never_started.id").touch()
    work=base/"never_started";work.mkdir()
    artifact=work/"note.txt";artifact.write_text("do not remove")
    events.mutate(home,"close","S1")
    record=events.resolve_event(home,"S1")["entrants"]["never_started"]
    assert record["state"]=="withdrawn" and record["withdrawn_reason"]=="organizer_sealed_before_start"
    assert artifact.read_text()=="do not remove"
    assert not (base/"never_started.clock.json").exists()
    with pytest.raises(ValueError):
        events.bind_run(home,"S1","bad",["never_started"],{"never_started":events._model_hashes(eligible)})
    events.bind_run(home,"S1","sealed_league",["completed"],{"completed":events._model_hashes(eligible)})
    assert events.resolve_event(home,"S1")["runs"]["sealed_league"]["roster"]==["completed"]


def test_run_lease_exclusive(home):
    with events.run_lease(home,"same_run"):
        with pytest.raises(ValueError):
            with events.run_lease(home,"same_run"):
                pass
    with events.run_lease(home,"same_run"):
        pass

def local_service(home):
    svc = dashboard_server.ArenaHubService(Path(__file__).resolve().parents[1])
    svc.root,svc.results_dir,svc.submissions_dir=home,home/"results",home/"submissions"
    return svc


def test_unranked_ownership_and_frozen_practice(home):
    svc=local_service(home)
    s1=events.resolve_event(home)
    events.mutate(home,"create","S2")
    old=home/"results/events/S1"/events.STRONG
    (home/"submissions"/events.STRONG/"policy.onnx").write_bytes(b"new")
    path,_=svc._practice_spec("submissions/"+events.STRONG,s1)
    assert Path(path)==old
    for kind in ("open","pure_rl"):
        folder=svc.results_dir/kind
        folder.mkdir()
        (folder/"leaderboard.json").write_text(json.dumps(dict(event_id="S2",track=kind,matches=[],leaderboard=[])))
        assert svc.get_tournament(kind)["event_id"]=="S2"
    assert not svc.list_tournaments("S1")["tournaments"]
    assert len(svc.list_tournaments("S2")["tournaments"])==2
    assert not events.summary(home)["comparison"]["events"]
    with pytest.raises(ValueError):svc.start_play_session(dict(event_id="S2",p2_spec="seat:foreign"))
    with pytest.raises(ValueError):svc.get_or_generate_replay(dict(event_id="S2",p1_spec="seat:foreign"))


def test_qa_foreign_resume_and_audit(home):
    svc=local_service(home)
    for sid,harness in [("qa_123","qa"),("new","qa"),("qa_test","codex")]:
        with pytest.raises(ValueError):events.reserve_entrant(home,sid,harness)
    assert events.summary(home)["events"][0]["phase"]=="筹备中"
    own=submitted(home,"old","dsh","S1")
    assert svc.preflight("S1")["errors"]
    events.bind_run(home,"S1","old_run",["old"],{"old":events._model_hashes(own)},
                    request=dict(event_id="S1",name="old_run",track="league"))
    events.mutate(home,"create","S2")
    with pytest.raises(ValueError,match="其他赛季"):
        svc.start_tournament_job(dict(name="old_run",event_id="S2",resume=True))
    with pytest.raises(ValueError):events.mutate(home,"archive","S2")
    assert events.summary(home)["events"][0]["phase"]=="待恢复"
    broken=home/"results"/"old_run"/"leaderboard.json"
    broken.parent.mkdir()
    broken.write_text("{")
    assert len(events.summary(home)["events"])==2
    assert not svc.list_tournaments("S2")["unfinished"]
    assert svc.list_tournaments("S1")["unfinished"]==["old_run"]


def test_duplicate_weight_preflight(home,monkeypatch):
    for name in ["first","second"]:
        submitted(home,name,"dsh","S1")
    monkeypatch.setattr(dashboard_server,"catalog",lambda *args:[
        dict(name=k,league_eligible=True,status="已交卷",hash="same") for k in ["first","second"]])
    assert "重复" in local_service(home).preflight("S1")["errors"][0]
