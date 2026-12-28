"""Opt-in Windows end-to-end rehearsal using two new seats, never a real entrant."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
seats = root/"results/seats"
created = []
server = None


def connect():
    global server
    if server:
        server.stdin.close()
        server.wait(timeout=10)
    server = subprocess.Popen([sys.executable, "-I", str(root/"scripts/seat.py"), "qa", "--sessions"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def call(code, token="", fail=False):
    code = f"BVN_USE {token}\n{code}" if token else code
    msg = dict(id=1, jsonrpc="2.0", method="tools/call", params=dict(name="arena_python", arguments=dict(code=code)))
    server.stdin.write(json.dumps(msg).encode()+b"\n")
    server.stdin.flush()
    response = json.loads(server.stdout.readline())
    if "error" in response:
        raise RuntimeError(response["error"])
    result = response["result"]
    text = result["content"][0]["text"]
    assert result["isError"] == fail, text[-1000:]
    return text


def fresh():
    msg = call("BVN_NEW")
    name, key = msg.split()[0], re.search(r"BVN_USE (\w+)", msg)[1]
    assert name == "qa_" + key[:8]
    created.append(name)
    print(name, flush=True)
    return key


def wait_for(token, expected, failed=False):
    for _ in range(180):
        time.sleep(1)
        try:
            status = call("BVN_STATUS", token)
        except AssertionError as err:
            if failed and expected in str(err):
                return
            raise
        if expected in status:
            print(status.splitlines()[0], flush=True)
            return
        assert "exit=" not in status.splitlines()[0], status[-1000:]
    raise TimeoutError(expected)


try:
    connect()
    call("BVN_CLOCK", fail=True)
    a, b = fresh(), fresh()
    assert a != b
    assert "尚未开始" in call("BVN_CLOCK", b)
    call("BVN_RULES", a)
    assert "probe.py" in call("BVN_DRILLS", a)
    assert "尚未开始" in call("BVN_CLOCK", b)
    call(f"""from pathlib import Path
try: Path('../{created[1]}/starter_kit/SPEC.md').read_bytes()
except PermissionError: pass
else: raise AssertionError('cross-seat read')""", a)
    start = time.monotonic()
    call("""BVN_START
import os, sys, subprocess, json
from pathlib import Path
d = Path('results/live')
d.mkdir(parents=True)
(d/'plan.json').write_text(json.dumps(dict(reason='frozen pool', selfplay=1,explore={'3':0.2},block=.1,reserve=.2,avoid=.1,drills=[dict(name='barrage',weight=1)])))
subprocess.run([sys.executable,'-u','starter_kit/train_strong_benchmark.py','--name',os.environ['BVN_SEAT'],
 '--artifacts-dir',str(d),'--num-envs','64','--hidden','64','--seq-len','8','--rollout-len','64',
 '--max-wall-sec','100','--decision-only','--eval-every','0','--log-every','1','--skip-final-eval'],check=True)
""", a)
    print("start seconds", time.monotonic()-start, flush=True)
    call("BVN_START\nprint(1)", a, fail=True)
    connect()
    assert "无后台" in call("BVN_STATUS", b)
    wait_for(a, "recWR")
    call("""from pathlib import Path
import json
p=Path('results/live/plan.json')
p.with_suffix('.tmp').write_text(json.dumps(dict(reason='second',entropy=0.033,selfplay=.4)))
p.with_suffix('.tmp').replace(p)
""", a)
    wait_for(a, "second")
    call("""from pathlib import Path
import json
p=Path('results/live/plan.json')
p.with_suffix('.tmp').write_text(json.dumps(dict(reason='finish',stop=True)))
p.with_suffix('.tmp').replace(p)
""", a)
    wait_for(a, "exit=0")
    receipt = json.loads((seats/created[0]/"submissions"/created[0]/"training_receipt.json").read_text("utf8"))
    assert receipt["meta"]["stop_reason"] == "agent_stop"
    assert len(receipt["meta"]["changes"]) == 3
    print(call("""import os,sys,subprocess
subprocess.run([sys.executable,'-m','bvn_arena.cli','validate','submissions/'+os.environ['BVN_SEAT'],'--track','pure_rl'],check=True)""",a)[-550:],flush=True)
    assert receipt["meta"]["opponent_draws"]["drill:barrage"] == 16
    assert "spent" in receipt["meta"]["signals"]
    print(call("""import os,sys,subprocess
subprocess.run([sys.executable,'starter_kit/probe.py','--bot','submissions/'+os.environ['BVN_SEAT'],
 '--out','results/probe.json','--limit','90','--fighters','sasuke'],check=True)""",a),flush=True)
    call("BVN_START\nimport time;time.sleep(90)", a)
    call("BVN_CANCEL", a)
    wait_for(a, "exit=130", True)
    print("PASS")
finally:
    if server:
        server.stdin.close()
        server.wait(timeout=10)
    for name in created:
        path = seats/(name+".clock.json")
        if path.exists():
            record = json.loads(path.read_text())
            record["deadline"] = time.time()
            tmp = path.with_suffix(".qa.tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
