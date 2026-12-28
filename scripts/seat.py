"""Host-only launcher. Create a fresh AppContainer identity per Windows entrant."""
import ctypes as c
import time
import math
from contextlib import contextmanager
from ctypes import wintypes as w
import os
import json
import msvcrt
import tempfile
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "results" / "seats"
RUNTIME = ROOT / "runtime"
P = c.c_void_p
D = w.DWORD

kernel = c.WinDLL("kernel32", use_last_error=True)
userenv = c.WinDLL("userenv", use_last_error=True)


class Capabilities(c.Structure):
    _fields_ = [("sid", P), ("caps", P), ("count", D), ("reserved", D)]


class Startup(c.Structure):
    _fields_ = [("size", D), ("strings", P * 3), ("coordinates", D * 7),
                ("flags", D), ("show", w.WORD), ("reserved", w.WORD), ("data", P),
                ("stdin", P), ("stdout", P), ("stderr", P), ("attributes", P)]


class Process(c.Structure):
    _fields_ = [("process", P), ("thread", P), ("pid", D), ("tid", D)]


def check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


def grant(path, sid, permission):
    value = w.LPWSTR()
    check(c.windll.advapi32.ConvertSidToStringSidW(sid, c.byref(value)))
    try:
        subprocess.run(["icacls", str(path), "/grant", f"*{value.value}:(OI)(CI){permission}"],
                       check=True, stdout=subprocess.DEVNULL)
    finally:
        kernel.LocalFree(value)


CLOCK_DIR = ROOT
DURATION = 45 * 60
PREFLIGHT = """import os, sys, subprocess
from bvn_arena.budget import compute_ruleset_fingerprint, verify_training_receipt
from bvn_arena.bot_api import load_bot_from_spec
import torch
print(os.environ["BVN_SEAT"], os.environ["BVN_KIT_SHA256"], compute_ruleset_fingerprint(), flush=True)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
for spec in ("builtin:VERY_HARD", "builtin:HELL"):
    print(spec, load_bot_from_spec(spec).name)
strong = "submissions/strong_rl_benchmark"
if os.path.isdir(strong):
    rec = verify_training_receipt(strong)
    print(strong, load_bot_from_spec(strong).name, rec["model_sha256"])
else:
    print("Strong_RL unavailable")
subprocess.run([sys.executable, "-I", "-m", "bvn_arena.cli", "validate", "starter_kit/example_bot", "--track", "open"], check=True)
"""


def validate_name(seat):
    if (not re.fullmatch("[a-z][a-z0-9_]{0,23}", seat) or
            seat in {"runtime", "build", "strong_rl_benchmark"} or os.path.isreserved(seat)):
        raise ValueError("Use a unique lowercase agent ID, e.g. agent_a")


def clock(seat, start=False):
    validate_name(seat)
    if not (ROOT / (seat + ".id")).is_file():
        raise ValueError("Prepare the agent first")
    path = CLOCK_DIR / (seat + ".clock.json")
    if not start:
        return json.loads(path.read_text("utf8")) if path.exists() else None

    # Serialize only admission. Separate MCP processes share the same two places.
    with (CLOCK_DIR / "admission.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        record = clock(seat)
        if record:
            return record
        active = sum(remaining(json.loads(p.read_text("utf8"))) > 0
                     for p in CLOCK_DIR.glob("*.clock.json"))
        if active >= 2:
            raise ValueError("已有两名选手在工作，请稍后重试。你的计时尚未开始。")
        now = time.time()
        record = dict(start=now, deadline=now + DURATION, end_tick=time.monotonic() + DURATION)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record), encoding="utf8")
        tmp.replace(path)
        return record


def remaining(record):
    return min(record["deadline"] - time.time(),
               record["end_tick"] - time.monotonic())


def clock_status(record):
    if record is None:
        return "尚未开始，发送 BVN_RULES 或执行 Python 开始个人 45 分钟计时"
    left = remaining(record)
    if left <= 0:
        return "已截止，席位已锁定"
    seconds = math.ceil(left)
    phase = "请收尾，剩余" if left <= 300 else "个人剩余"
    end = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record["deadline"]))
    return f"{phase} {seconds//60:02d}:{seconds%60:02d} | 截止 {end}"


MODEL_FILES = ("manifest.json", "policy.onnx", "training_receipt.json")
BENCH_NAME = "strong_rl_benchmark"


def prepare(seat):
    validate_name(seat)
    source = ROOT.parents[1] / "submissions" / BENCH_NAME
    if not all((source / f).is_file() for f in MODEL_FILES):
        raise ValueError("Missing Strong_RL reference")
    run(seat, ["--init"])
    target = ROOT / seat / "submissions" / BENCH_NAME
    target.mkdir(parents=True)
    for filename in MODEL_FILES:
        (target / filename).write_bytes((source / filename).read_bytes())
    run(seat, ["--config"])
    print(ROOT / (seat + ".mcp.json"))


# An atomic process-creation job list prevents even a short-lived launcher
# from leaving an unsupervised worker behind. The handle is never inherited.
class Limits(c.Structure):
    _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong),
                ("flags", D), ("min_ws", c.c_size_t), ("max_ws", c.c_size_t),
                ("processes", D), ("affinity", c.c_size_t), ("priority", D),
                ("scheduling", D), ("io", c.c_ulonglong * 6),
                ("memory", c.c_size_t * 4)]


@contextmanager
def bounded_job():
    kernel.CreateJobObjectW.restype = P
    job = P(kernel.CreateJobObjectW(None, None))
    check(job.value)
    try:
        limits = Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        check(kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))
        yield job
    finally:
        kernel.CloseHandle(job)


def run(seat, args, streams=None):
    if args in (["--init"], ["--config"]):
        return launch(seat, args, streams)
    with bounded_job() as job:
        return launch(seat, args, streams, job)


def launch(seat, args, streams=None, job=None):
    validate_name(seat)
    work = ROOT / seat
    ident = ROOT / (seat + ".id")
    sid = P()
    if args == ["--config"]:
        if not ident.is_file():
            raise ValueError("Seat has not been initialized")
        config = {"mcpServers": {"bvn": {
            "command": sys.executable,
            "args": ["-I", str(Path(__file__).resolve()), seat, "--serve"],
        }}}
        with (ROOT / (seat + ".mcp.json")).open("x", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
        return 0
    if args == ["--init"]:
        if work.exists() or ident.exists() or not (RUNTIME / "python.exe").is_file():
            raise ValueError("Need a fresh seat and a prepared runtime")
        name = "BVNArena." + uuid4().hex
        hr = userenv.CreateAppContainerProfile(name, name, name, None, 0, c.byref(sid))
        if hr:
            raise OSError(hex(hr & 0xffffffff))
        work.mkdir()
        with ZipFile(ROOT / "kit.zip") as kit:
            kit.extractall(work)
        (work / "tmp").mkdir()
        grant(RUNTIME, sid, "RX")
        grant(work, sid, "M")
        ident.write_text(name, encoding="ascii")
        return 0
    timer = clock(seat, start=args != ["-I", "-c", PREFLIGHT])
    if timer and remaining(timer) <= 0:
        return 124
    name = ident.read_text(encoding="ascii")
    if userenv.DeriveAppContainerSidFromAppContainerName(name, c.byref(sid)):
        raise OSError("Cannot derive seat SID")
    # PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, zero network capabilities.
    count = 3 if streams else 2
    size = c.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, count, 0, c.byref(size))
    attrs = c.create_string_buffer(size.value)
    check(kernel.InitializeProcThreadAttributeList(attrs, count, 0, c.byref(size)))
    caps = Capabilities(sid, None, 0, 0)
    check(kernel.UpdateProcThreadAttribute(attrs, 0, 0x20009, c.byref(caps), c.sizeof(caps), None, None))
    check(kernel.UpdateProcThreadAttribute(attrs, 0, 0x2000D, c.byref(job), c.sizeof(job), None, None))
    si = Startup(size=c.sizeof(Startup), attributes=c.addressof(attrs))
    if streams:
        # Pass only the two temporary files. Never inherit the MCP transport.
        handles = (P * 2)(*(msvcrt.get_osfhandle(f.fileno()) for f in streams))
        for handle in handles:
            os.set_handle_inheritable(handle, True)
        check(kernel.UpdateProcThreadAttribute(attrs, 0, 0x20002, handles, c.sizeof(handles), None, None))
        si.flags = 0x100
        si.stdin, si.stdout = handles
        si.stderr = si.stdout
    proc = Process()
    win = os.environ["SystemRoot"]
    env = dict(SystemRoot=win, WINDIR=win, PATH=f"{RUNTIME};{win}\\System32;{win}",
               BVN_SEAT=seat, BVN_KIT_SHA256=hashlib.sha256((ROOT/"kit.zip").read_bytes()).hexdigest(),
               USERNAME=seat, USERPROFILE=str(work), HOME=str(work), TEMP=str(work/"tmp"), TMP=str(work/"tmp"),
               LOCALAPPDATA=str(work/"tmp"), APPDATA=str(work/"tmp"), PYTHONUTF8="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    if timer:
        env.update(BVN_DEADLINE=str(timer["deadline"]), BVN_START=str(timer["start"]))
    block = c.create_unicode_buffer("".join(f"{k}={v}\0" for k,v in sorted(env.items())))
    exe = str(RUNTIME / "python.exe")
    cmd = c.create_unicode_buffer(subprocess.list2cmdline([exe, "-X", "utf8", "-u", *args]))
    try:
        if timer and remaining(timer) <= 0:
            return 124
        check(kernel.CreateProcessW(exe, cmd, None, None, bool(streams), 0x80400, block, str(work),
                                    c.byref(si), c.byref(proc)))
    finally:
        kernel.DeleteProcThreadAttributeList(attrs)
        c.windll.advapi32.FreeSid(sid)
    kernel.CloseHandle(P(proc.thread))
    try:
        while True:
            left = remaining(timer) if timer else None
            if left is not None and left <= 0:
                check(kernel.TerminateJobObject(job, 124))
                kernel.WaitForSingleObject(P(proc.process), 5000)
                return 124
            result = kernel.WaitForSingleObject(P(proc.process), -1 if left is None else min(500, math.ceil(left * 1000)))
            if result == 0:
                break
            check(result == 258)
        code = D()
        check(kernel.GetExitCodeProcess(P(proc.process), c.byref(code)))
        return code.value
    finally:
        kernel.CloseHandle(P(proc.process))


def execute(seat, code):
    if not isinstance(code, str) or len(code) > 1_000_000:
        raise ValueError("Expected Python source, up to one million characters")
    command = code.strip()
    if command in ("BVN_CLOCK", "BVN_RULES"):
        record = clock(seat, start=command == "BVN_RULES")
        text = f"{seat} {clock_status(record)}"
        if command == "BVN_RULES":
            with ZipFile(ROOT / "kit.zip") as kit:
                text += "\n" + kit.read("starter_kit/AGENT_PROMPT_TEMPLATE.md").decode("utf8")
        return {"isError": False, "content": [{"type": "text", "text": text}]}
    args = ["-I", "-c", PREFLIGHT] if command == "BVN_CHECK" else ["-"]
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
        source.write(code.encode("utf-8"))
        source.seek(0)
        rc = run(seat, args, (source, output))
        output.seek(0)
        data = output.read(65537)
        text = data[:65536].decode("utf-8", "replace")
        if len(data) > 65536:
            text += "\n[truncated at 64 KiB]"
        text += "\n" + clock_status(clock(seat))
        return {"isError": bool(rc), "content": [{"type": "text", "text": f"exit={rc}\n{text}"}]}


def serve(seat):
    """Minimal stdio MCP server with a host-selected, immutable seat."""
    tool = {"name": "arena_python", "description": (
        "Run Python in your assigned BVN seat. Each call starts fresh. Files persist. "
        "BVN_RULES or Python starts your 45 minutes. BVN_CLOCK and BVN_CHECK are free before start. "
        "Read starter_kit/AGENT_PROMPT_TEMPLATE.md and SPEC.md first. "
        "Use sys.executable for subprocesses. BVN_SEAT and BVN_KIT_SHA256 are in os.environ."),
        "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}},
                        "required": ["code"], "additionalProperties": False}}
    for line in sys.stdin.buffer:
        response = {"jsonrpc": "2.0", "id": None}
        try:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            response["id"] = msg["id"]
            method = msg["method"]
            params = msg.get("params", {})
            if method == "initialize":
                response["result"] = {"protocolVersion": params["protocolVersion"],
                                      "capabilities": {"tools": {}},
                                      "serverInfo": {"name": "bvn-seat", "version": "1.0"}}
            elif method == "ping":
                response["result"] = {}
            elif method == "tools/list":
                response["result"] = {"tools": [tool]}
            elif method == "tools/call" and params["name"] == tool["name"]:
                response["result"] = execute(seat, params["arguments"]["code"])
            else:
                response["error"] = {"code": -32601, "message": "Unknown method"}
        except Exception as exc:
            response["error"] = {"code": -32603, "message": str(exc)}
        print(json.dumps(response), flush=True)


def cup(names):
    """Freeze only the requested entrants. No participant Python runs on the host."""
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Supply at least two different agent IDs")
    for name in names:
        record = clock(name)
        if record is None or remaining(record) > 0:
            raise ValueError(f"{name}: {clock_status(record)}")
    base = ROOT.parent / ("cup_" + time.strftime("%Y%m%d_%H%M%S"))
    base.mkdir()
    cli = [sys.executable, "-I", "-m", "bvn_arena.cli"]
    bots = []
    for name in names:
        folder = ROOT
        for part in (name, "submissions", name):
            folder /= part
            if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
                raise ValueError(f"Invalid submission directory: {folder}")
        target = base / name
        target.mkdir()
        for filename in MODEL_FILES:
            src = folder / filename
            if src.is_symlink() or not src.is_file() or src.stat().st_nlink != 1:
                raise ValueError(f"Expected a regular file: {src}")
            (target / filename).write_bytes(src.read_bytes())
        manifest = json.loads((target / "manifest.json").read_text("utf8"))
        if (manifest.get("type"), manifest.get("model_path"), manifest.get("name")) != (
                "onnx", "policy.onnx", name):
            raise ValueError(f"{name}: expected matching name and policy.onnx")
        subprocess.run(cli + ["validate", str(target), "--track", "pure_rl"], check=True)
        bots.append(str(target))
    subprocess.run(cli + ["tournament", "--track", "pure_rl", "--maps", "all",
                          "--workers", "2", "--bots", *bots, "--out", str(base / "_matches")],
                   check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cup"]:
        cup(sys.argv[2:])
    elif sys.argv[2:] == ["--prepare"]:
        prepare(sys.argv[1])
    elif sys.argv[2:] == ["--clock"]:
        print(clock_status(clock(sys.argv[1])))
    elif sys.argv[2:] == ["--serve"]:
        serve(sys.argv[1])
    else:
        sys.exit(run(sys.argv[1], sys.argv[2:]))
