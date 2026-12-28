"""Exercise the actual MCP channel and deny access to adjacent entrant files."""
import json
import importlib.util
import socket
import subprocess
import sys
from pathlib import Path

script = Path(__file__).with_name("seat.py").resolve()
spec = importlib.util.spec_from_file_location("seat_check", script)
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)
a, b = sys.argv[1:]
if a == b or host.clock(a) or host.clock(b):
    raise SystemExit("请在正式计时前运行隔离检查")
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    for seat, peer in [(a, b), (b, a)]:
        code = f"""
from pathlib import Path
import os, socket, subprocess, sys
from bvn_arena.constants import HIDDEN_MAPS
from bvn_arena.budget import compute_ruleset_fingerprint
assert not HIDDEN_MAPS
print(os.environ["BVN_SEAT"], os.environ["BVN_KIT_SHA256"], compute_ruleset_fingerprint())
assert Path("starter_kit/SPEC.md").is_file()
for p in ["../{peer}/starter_kit/SPEC.md", "../../../README.md", "../../../data/maps/hidden", "../{peer}.id"]:
    try:
        with open(p, "rb"): pass
    except PermissionError: print("denied", p)
    else: raise AssertionError(p)
try:
    with open("../runtime/python.exe", "r+b"): pass
except PermissionError: print("runtime read only")
else: raise AssertionError("runtime writable")
with socket.socket() as s:
    s.settimeout(2)
    assert s.connect_ex(("127.0.0.1", {listener.getsockname()[1]})) != 0
print("loopback denied")
subprocess.run([sys.executable, "-c", "open('../../../README.md')"], check=False)
print("ok")
"""
        # Only this operator-side test process runs the fixed denial probe.
        host.PREFLIGHT = code
        probe = host.execute(seat, "BVN_CHECK")
        print(probe, flush=True)
        assert not probe["isError"] and "PermissionError" in probe["content"][0]["text"]
        requests = [{"method":"initialize","params":{"protocolVersion":"2025-06-18"}},
                    {"method":"tools/list"},
                    {"method":"tools/call","params":{"name":"arena_python","arguments":{"code":"BVN_CLOCK"}}},
                    {"method":"tools/call","params":{"name":"arena_python","arguments":{"code":"BVN_CHECK"}}}]
        messages = "".join(json.dumps(dict(q, id=i, jsonrpc="2.0"))+"\n" for i,q in enumerate(requests))
        config = script.parents[1] / "results" / "seats" / (seat + ".mcp.json")
        server = json.loads(config.read_text(encoding="utf-8"))["mcpServers"]["bvn"]
        assert server["args"] == ["-I", str(script), seat, "--serve"]
        assert Path(server["command"]).resolve() == Path(sys.executable).resolve()
        reply = subprocess.check_output([sys.executable, *server["args"]],
                                        input=messages.encode(), timeout=90)
        rows = [json.loads(line) for line in reply.splitlines()]
        print(rows[-1], flush=True)
        assert len(rows)==4 and not rows[2]["result"]["isError"] and not rows[3]["result"]["isError"]
        assert host.clock(seat) is None
        assert "VALIDATION PASSED" in rows[-1]["result"]["content"][0]["text"]
