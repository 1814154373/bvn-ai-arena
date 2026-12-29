"""Opt-in Windows end-to-end rehearsal using two new seats, never a real entrant."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import shutil
import uuid
import _winapi

# Exercise production launcher paths under a separate project. Only the installed
# runtime is shared. No production clock, session, registry or kit can be edited.
project = Path(__file__).resolve().parents[1]
root = project/"results"/"qa_checks"/uuid.uuid4().hex[:10]
seats = root/"results/seats"
seats.mkdir(parents=True)
(root/"scripts").mkdir()
shutil.copyfile(project/"scripts/seat.py", root/"scripts/seat.py")
shutil.copytree(project/"data",root/"data")
for role in ("medium_rl_benchmark","strong_rl_benchmark"):
    for filename in ("manifest.json","training_receipt.json","policy.onnx"):
        (root/"submissions"/role).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(project/"submissions"/role/filename,root/"submissions"/role/filename)
subprocess.run([sys.executable, str(project/"scripts/package_training_kit.py"), str(seats/"session-kit.zip")],check=True)
_winapi.CreateJunction(str(project/"results/seats/runtime"),str(seats/"runtime"))
print("Isolated rehearsal",root,flush=True)
created = []
server = None


def connect():
    global server
    if server:
        server.stdin.close()
        server.wait(timeout=10)
    server = subprocess.Popen([sys.executable, "-I", str(root/"scripts/seat.py"), "rehearsal", "--sessions"],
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
    assert name == "rehearsal_" + key[:8]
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
    subprocess.run([sys.executable,"-I",str(root/"scripts/seat.py"),"--events","init"],
                   stdout=subprocess.DEVNULL,check=True)
    connect()
    call("BVN_CLOCK", fail=True)
    a, b = fresh(), fresh()
    assert a != b
    checks=call("BVN_CHECK",a)
    assert all(ref in checks for ref in ("builtin:HELL","medium_rl_benchmark","strong_rl_benchmark"))
    assert "builtin:VERY_HARD" not in checks and "尚未开始" in call("BVN_CLOCK",a)
    assert "尚未开始" in call("BVN_CLOCK", b)
    rules=call("BVN_RULES", a)
    assert all(text in rules for text in ("BVN_METRICS","submissions/medium_rl_benchmark","submissions/strong_rl_benchmark"))
    print(call("""from bvn_arena.cli import _challenge_pool
import json,os
refs,bots,anchor=_challenge_pool('starter_kit/example_bot')
assert bots[1:]==[spec for _,spec,_ in json.loads(os.environ['BVN_BENCHMARKS'])]
assert anchor=='strong_rl_benchmark'
print('PASS frozen challenge',bots,anchor)""",a),flush=True)
    assert "--mirror" in call("BVN_DIAGNOSTICS", a)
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
 '--fighter-heads','--max-wall-sec','100','--decision-only','--eval-every','0','--log-every','1','--skip-final-eval'],check=True)
""", a)
    print("start seconds", time.monotonic()-start, flush=True)
    call("BVN_START\nprint(1)", a, fail=True)
    connect()
    assert "无后台" in call("BVN_STATUS", b)
    wait_for(a, "recWR")
    assert "steps" in call("BVN_METRICS", a)
    call("""from pathlib import Path
import json
p=Path('results/live/plan.json')
p.with_suffix('.tmp').write_text(json.dumps(dict(reason='second',entropy=0.033,selfplay=.4,snapshot_mode='argmax',loss_weights=[1,2,1,1],opponents={'builtin:L2':1})))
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

    if (seats/"runtime").is_junction():
        (seats/"runtime").rmdir()
