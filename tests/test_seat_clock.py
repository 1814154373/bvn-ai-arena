from pathlib import Path
import importlib.util
import json
import time
import tempfile
import unittest
import os

if os.name != "nt":
    raise unittest.SkipTest("Windows AppContainer only")

spec = importlib.util.spec_from_file_location("seat", Path(__file__).resolve().parents[1]/"scripts/seat.py")
seat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seat)


def test_host_timer(tmp_path, monkeypatch):
    monkeypatch.setattr(seat, "ROOT", tmp_path)
    monkeypatch.setattr(seat, "CLOCK_DIR", tmp_path)
    for name in ("ada", "bob", "cara"):
        (tmp_path/(name+".id")).touch()
        assert "尚未开始" in seat.execute(name, "BVN_CLOCK")["content"][0]["text"]
        assert seat.clock(name) is None
    monkeypatch.setattr(time, "time", lambda: 100)
    a = seat.clock("ada", True)
    assert a["deadline"] == 2800
    monkeypatch.setattr(time, "time", lambda: 200)
    b = seat.clock("bob", True)
    assert b["deadline"] == 2900
    assert seat.clock("ada", True) == a
    with unittest.TestCase().assertRaises(ValueError):
        seat.clock("cara", True)
    assert seat.clock("cara") is None
    monkeypatch.setattr(time, "time", lambda: a["deadline"])
    assert seat.execute("ada", "print(1)")["isError"]
    assert "已截止" in seat.execute("ada", "BVN_CLOCK")["content"][0]["text"]
    assert seat.clock("cara", True)["deadline"] == 5500
    assert seat.remaining(b) == 100


def test_roster_and_rules(tmp_path, monkeypatch):
    root = tmp_path / "seats"
    root.mkdir()
    monkeypatch.setattr(seat, "ROOT", root)
    monkeypatch.setattr(seat, "CLOCK_DIR", root)
    calls = []
    monkeypatch.setattr(seat.subprocess, "run", lambda cmd, check: calls.append(cmd))
    with seat.ZipFile(root/"kit.zip", "w") as kit:
        kit.writestr("starter_kit/AGENT_PROMPT_TEMPLATE.md", "test rules")
    names = ["ada", "bob", "cara"]
    for i, name in enumerate(names):
        monkeypatch.setattr(time, "time", lambda now=i*3000: now)
        (root/(name+".id")).touch()
        for command in ("BVN_METRICS", "BVN_DIAGNOSTICS"):
            assert "冻结包" in seat.execute(name, command)["content"][0]["text"]
            assert seat.clock(name) is None
        assert "test rules" in seat.execute(name, "BVN_RULES")["content"][0]["text"]
        folder = root/name/"submissions"/name
        folder.mkdir(parents=True)
        (folder/"manifest.json").write_text(json.dumps(dict(type="onnx", name=name, model_path="policy.onnx")))
        for f in ("bot.py", "policy.onnx", "training_receipt.json"):
            (folder/f).touch()
    with unittest.TestCase().assertRaises(ValueError):
        seat.cup(names)
    assert not calls
    monkeypatch.setattr(time, "time", lambda: 9000)
    seat.cup(names)
    assert len(calls) == 5 and "tournament" in calls[-1]
    bots = calls[-1][calls[-1].index("--bots")+1:calls[-1].index("--out")]
    assert bots[-3:-1] == ["builtin:VERY_HARD", "builtin:HELL"]
    assert Path(bots[-1]).name == calls[-1][calls[-1].index("--anchor")+1] == seat.BENCH_NAME
    assert [Path(b).name for b in bots[:-3]] == names
    assert all(not (Path(b)/"bot.py").exists() for b in bots)


if __name__ == "__main__":
    # Short drill on an existing test identity, entirely separate from the real race.
    with tempfile.TemporaryDirectory() as tmp:
        seat.CLOCK_DIR = Path(tmp)
        seat.DURATION = 6
        start = time.time()
        print(seat.execute("trial","import os; print(os.environ['BVN_DEADLINE'])"),flush=True)
        name = "tmp/timer_" + str(time.time_ns())
        source = f"""import subprocess,sys,time
subprocess.Popen([sys.executable,'-c',"import json
import time;open('{name}.started','w').close();time.sleep(7);open('{name}.late','w').close()"])
print('waiting',flush=True)
time.sleep(20)"""
        reply = seat.execute("trial",source)
        print(reply, time.time()-start, flush=True)
        assert "exit=124" in reply["content"][0]["text"]
        assert 5.9 < time.time()-start < 7.0
        assert seat.execute("trial","print(1)")["isError"]
        time.sleep(3)
        assert (seat.ROOT/"trial"/(name+".started")).exists()
        assert not (seat.ROOT/"trial"/(name+".late")).exists()
        print("deadline, child termination and lockout passed")


def test_shared_transport_requires_correct_token(tmp_path, monkeypatch):
    monkeypatch.setattr(seat, "ROOT", tmp_path)
    monkeypatch.setattr(seat, "CLOCK_DIR", tmp_path)

    def prepare(name, session):
        assert session
        (tmp_path/(name+".id")).touch()

    monkeypatch.setattr(seat, "prepare", prepare)
    monkeypatch.setattr(seat.events,"reserve_entrant",lambda *a: {"event_id":"S1"})
    monkeypatch.setattr(seat.events,"set_entrant_state",lambda *a:None)
    def issue():
        return seat.dispatch("harness", "BVN_NEW", True)["content"][0]["text"].splitlines()[1]
    first, second = issue(), issue()
    assert first != second
    assert seat.dispatch("harness", "BVN_CLOCK", True)["isError"]
    assert seat.dispatch("other", first+"\nBVN_CLOCK", True)["isError"]
    assert seat.dispatch("harness", first[:-2]+"zz\nBVN_CLOCK", True)["isError"]
    for header in (first, second):
        text = seat.dispatch("harness", header+"\nBVN_CLOCK", True)["content"][0]["text"]
        assert text.startswith("harness_"+header[8:16]) and "尚未开始" in text
