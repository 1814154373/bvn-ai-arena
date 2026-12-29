"""Host-only launcher. Create a fresh AppContainer identity per Windows entrant."""
import ctypes as c
import time
import math
from contextlib import contextmanager, nullcontext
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
from bvn_arena import event_registry as events
from bvn_arena import benchmarks

ROOT = Path(__file__).resolve().parents[1] / "results" / "seats"
RUNTIME = (ROOT / "runtime").resolve()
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
import json
for name, spec, tier in json.loads(os.environ["BVN_BENCHMARKS"]):
    rec = {} if spec.startswith("builtin:") else verify_training_receipt(spec)
    actual = load_bot_from_spec(spec).name
    if actual != name:
        raise ValueError("Unexpected benchmark name: " + actual)
    print(tier, spec, actual, rec.get("model_sha256", ""))
subprocess.run([sys.executable, "-I", "-m", "bvn_arena.cli", "validate", "starter_kit/example_bot", "--track", "open"], check=True)
"""


def validate_name(seat):
    if (not re.fullmatch("[a-z][a-z0-9_]{0,23}", seat) or
            seat in {"runtime", "build", benchmarks.STRONG, benchmarks.MEDIUM} or os.path.isreserved(seat)):
        raise ValueError("Use a unique lowercase agent ID, e.g. agent_a")


def clock(seat, start=False):
    validate_name(seat)
    if not (ROOT / (seat + ".id")).is_file():
        raise ValueError("Prepare the agent first")
    path = CLOCK_DIR / (seat + ".clock.json")
    if not start:
        return json.loads(path.read_text("utf8")) if path.exists() else None

    # Atomic event membership + existing global two-seat admission. Creating a new
    # season does not reset old clocks or invalidate an already-started old token.
    root=ROOT.parents[1]
    with (events._locked(root) if events.read_registry(root) is not None else nullcontext()):
        with (CLOCK_DIR / "admission.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            record = clock(seat)
            if record:
                return record
            reg=events.read_registry(root)
            if reg is not None:
                event, entrant=events.find_entrant(root,seat)
                if not entrant or entrant["state"]!="created":
                    raise ValueError("未登记赛事席位不能开始计时，请在本届使用 BVN_NEW")
                if event["registration"]!="open":
                    raise ValueError("该席位所属赛事已停止报名，未开始席位不得开新钟")
            active = sum(remaining(json.loads(p.read_text("utf8"))) > 0
                         for p in CLOCK_DIR.glob("*.clock.json"))
            if active >= 2:
                raise ValueError("已有两名选手在工作，请稍后重试。你的计时尚未开始。")
            now = time.time()
            duration = (event.get("config") or {}).get("training_seconds",DURATION) if reg else DURATION
            record = dict(start=now, deadline=now + duration, end_tick=time.monotonic() + duration)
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
BENCH_NAME = benchmarks.STRONG


def kit_path(seat):
    pinned = ROOT / (seat + ".kit.zip")
    return pinned if pinned.is_file() else ROOT / "kit.zip"


def prepare(seat, *, session=False):
    validate_name(seat)
    event_folder = events.season_assets(ROOT.parents[1], seat) if session else None
    source = event_folder or ROOT.parents[1] / "submissions"
    event = events.find_entrant(ROOT.parents[1],seat)[0] if event_folder else None
    lineup = benchmarks.lineup(event) if event else benchmarks.CURRENT
    models = [item.name for item in lineup if item.learned]
    for name in models:
        events._model_hashes(source / name)
    if (ROOT / seat).exists() or (ROOT / (seat + ".id")).exists():
        raise ValueError("Seat collision. Retry BVN_NEW.")
    latest = event_folder / "kit.zip" if event_folder else ROOT / "session-kit.zip"
    if latest.exists():
        with (ROOT / (seat + ".kit.zip")).open("xb") as file:
            file.write(latest.read_bytes())
    run(seat, ["--init"])
    for name in models:
        target = ROOT / seat / "submissions" / name
        target.mkdir(parents=True)
        for filename in MODEL_FILES:
            (target / filename).write_bytes((source / name / filename).read_bytes())
    if event:
        events.assert_models(ROOT / seat / "submissions",event)
    if benchmarks.MEDIUM in models:
        # Use this kit's CLI and public-only Python sources for new seats.
        # Reuse the frozen native build without editing the runtime used by old seats.
        package = ROOT / seat / "python" / "bvn_arena"
        binary, = (RUNTIME / "Lib/site-packages/bvn_arena").glob("_bvn_core*.pyd")
        (package / binary.name).write_bytes(binary.read_bytes())
    if session:
        return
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


def launch(seat, args, streams=None, job=None, cancel=None):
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
        with ZipFile(kit_path(seat)) as kit:
            kit.extractall(work)
        (work / "tmp").mkdir()
        grant(RUNTIME, sid, "RX")
        grant(work, sid, "M")
        ident.write_text(name, encoding="ascii")
        c.windll.advapi32.FreeSid(sid)
        return 0
    event, entry = validate_event_package(seat)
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
               BVN_SEAT=seat, BVN_KIT_SHA256=hashlib.sha256(kit_path(seat).read_bytes()).hexdigest(),
               USERNAME=seat, USERPROFILE=str(work), HOME=str(work), TEMP=str(work/"tmp"), TMP=str(work/"tmp"),
               LOCALAPPDATA=str(work/"tmp"), APPDATA=str(work/"tmp"), PYTHONUTF8="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", RAYON_NUM_THREADS="4")
    lineup = benchmarks.lineup(event) if entry else (
        benchmarks.CURRENT if (work/"submissions"/benchmarks.MEDIUM).is_dir() else benchmarks.LEGACY)
    env["BVN_BENCHMARKS"] = json.dumps(lineup)
    if lineup == benchmarks.CURRENT:
        env["PYTHONPATH"] = str(work/"python")
    if entry:
        env["BVN_EVENT_ID"] = event["event_id"]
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
            if cancel and cancel.exists():
                check(kernel.TerminateJobObject(job, 130))
                kernel.WaitForSingleObject(P(proc.process), 5000)
                return 130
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


def validate_event_package(seat):
    root=ROOT.parents[1]
    event, entry=events.find_entrant(root,seat)
    if not entry and events.read_registry(root) is not None:
        previous=clock(seat)
        if previous is None or remaining(previous)<=0:
            raise ValueError("未登记到本届的旧席位不能训练，请先 BVN_NEW")
    if entry:
        if entry["state"] != "created":
            raise ValueError("席位未就绪")
        events.assert_assets(ROOT.parents[1],event)
        if events._digest(kit_path(seat)) != event["kit_sha256"]:
            raise ValueError("本席位训练包与赛事冻结版本不符")
        events.assert_models(ROOT/seat/"submissions",event)
    return event, entry


def execute(seat, code):
    if not isinstance(code, str) or len(code) > 1_000_000:
        raise ValueError("Expected Python source, up to one million characters")
    command = code.strip()
    if command != "BVN_CLOCK":
        validate_event_package(seat)
    if command in ("BVN_METRICS", "BVN_DIAGNOSTICS"):
        with ZipFile(kit_path(seat)) as kit:
            if "starter_kit/DIAGNOSTICS.md" not in kit.namelist():
                return reply("本届冻结包不含新版诊断，请按 BVN_RULES 使用原工具。未启动计时。")
            if command == "BVN_DIAGNOSTICS":
                record = clock(seat, start=True)
                return reply(clock_status(record) + "\n" + kit.read("starter_kit/DIAGNOSTICS.md").decode("utf8"))
        # Run only inside the seat, like any other entrant Python request.
        code = 'import runpy; runpy.run_path("starter_kit/training_insights.py", run_name="__main__")'
    if command in ("BVN_CLOCK", "BVN_RULES", "BVN_DRILLS"):
        record = clock(seat, start=command != "BVN_CLOCK")
        event, entrant = events.find_entrant(ROOT.parents[1], seat)
        if command=="BVN_CLOCK" and entrant and entrant["state"]=="withdrawn":
            return reply(f"{seat} {event['event_id']} 未开始，报名已撤回（未计时）")
        text = f"{seat} {event['event_id']+' ' if event else ''}{clock_status(record)}"
        if command != "BVN_CLOCK":
            with ZipFile(kit_path(seat)) as kit:
                page = "starter_kit/AGENT_PROMPT_TEMPLATE.md" if command == "BVN_RULES" else "starter_kit/DRILLS.md"
                if page not in kit.namelist():
                    return reply(text + " 该席位已锁定旧训练包，未包含此说明。", True)
                text += "\n" + kit.read(page).decode("utf8")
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


def reply(text, error=False):
    return {"isError": error, "content": [{"type": "text", "text": text}]}


def new_session(harness):
    validate_name(harness)
    # MCP clients can multiplex conversations on the very same stdio stream.
    # Never use a process-global "current" seat or trust a client-supplied path.
    token = uuid4().hex
    name = harness[:15] + "_" + token[:8]
    event = events.reserve_entrant(ROOT.parents[1], name, harness)
    try:
        prepare(name, session=True)
        with (ROOT / (name + ".session")).open("x", encoding="ascii") as f:
            json.dump([harness, hashlib.sha256(token.encode()).hexdigest()], f)
        events.set_entrant_state(ROOT.parents[1],name,"created")
    except Exception:
        events.set_entrant_state(ROOT.parents[1],name,"failed")
        raise
    return reply(f"{name} {event['event_id']} 未计时。仅本会话使用，重连沿用。每次 code 首行必须为\n"
                 f"BVN_USE {token}\n第二行先发 BVN_RULES。不要在报告中公开令牌。")


def supervise(seat, jid):
    validate_name(seat)
    if not re.fullmatch("[a-f0-9]{32}", jid):
        raise ValueError("Invalid job")
    folder = ROOT / (seat + ".jobs") / jid
    try:
        with (folder/"source").open("rb") as src, (folder/"log").open("wb") as out, bounded_job() as job:
            rc = launch(seat, ["-"], (src, out), job, folder/"cancel")
        status = f"exit={rc}"
    except Exception as exc:
        status = f"failed: {exc}"
    tmp = folder/"done.tmp"
    tmp.write_text(status, encoding="utf8")
    tmp.replace(folder/"done")


def background(seat, code):
    root = ROOT / (seat + ".jobs")
    root.mkdir(exist_ok=True)
    with (root/"lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        current = root/"current"
        jid = current.read_text("ascii") if current.exists() else None
        folder = root/jid if jid else None
        active = folder and not (folder/"done").exists()
        if code.startswith("BVN_START\n"):
            if active:
                return reply("作业仍在运行，先 BVN_STATUS", True)
            record = clock(seat, True)
            if remaining(record) <= 0:
                return reply(clock_status(record), True)
            jid = uuid4().hex
            folder = root/jid
            folder.mkdir()
            (folder/"source").write_text(code.split("\n", 1)[1], encoding="utf8")
            subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), seat, "--worker", jid],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
            current.write_text(jid, encoding="ascii")
            return reply(f"{seat} started {jid} | BVN_STATUS | {clock_status(record)}")
        if not folder:
            return reply("无后台作业")
        if active and code == "BVN_CANCEL":
            (folder/"cancel").touch()
        status = ("cancelling" if (folder/"cancel").exists() else "running") if active else (
            folder/"done").read_text("utf8")
        tail = ""
        if (folder/"log").exists():
            with (folder/"log").open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 8192))
                tail = stream.read(8192).decode("utf8", "replace")
        return reply(f"{seat} {jid} {status} | {clock_status(clock(seat))}\n{tail}",
                     not active and status != "exit=0")


def dispatch(harness, code, sessions_only=False):
    if not isinstance(code, str) or len(code) > 1_000_000:
        raise ValueError("Invalid source or over 1M characters")
    code = code.replace("\r\n", "\n")
    validate_name(harness)
    if code.strip() == "BVN_NEW":
        return new_session(harness)
    seat = harness
    if code.startswith("BVN_USE "):
        header, _, code = code.partition("\n")
        token = header[8:].strip()
        if not re.fullmatch("[a-f0-9]{32}", token):
            return reply("Invalid session token", True)
        seat = harness[:15] + "_" + token[:8]
        session = ROOT / (seat + ".session")
        if not session.exists() or json.loads(session.read_text("ascii")) != [
                harness, hashlib.sha256(token.encode()).hexdigest()]:
            return reply("Invalid session token", True)
    elif sessions_only or (ROOT / (seat + ".session")).exists() or (
            (record := clock(seat)) and remaining(record) <= 0):
        return reply("请先 BVN_NEW 新建独立席位。已有新席位请带 BVN_USE 令牌。", True)
    if code.startswith("BVN_START\n") or code.strip() in ("BVN_STATUS", "BVN_CANCEL"):
        if code.startswith("BVN_START\n"):
            validate_event_package(seat)
        return background(seat, code if code.startswith("BVN_START\n") else code.strip())
    return execute(seat, code)


def serve(seat, sessions_only=False):
    """Route fixed seats and token-scoped sessions over a shared stdio server."""
    tool = {"name": "arena_python", "description": (
        "New conversation: send BVN_NEW once to join the organizer-selected event. Prefix every subsequent code with BVN_USE <token> and newline. BVN_START then newline + Python for background, BVN_STATUS for tail, BVN_CANCEL kills. "
        "New kits: BVN_METRICS for live fighter, matchup and mirror summaries, BVN_DIAGNOSTICS for instructions (both timed). BVN_DRILLS for optional curricula and diagnostic probes. BVN_RULES, BVN_DRILLS or Python starts your 45 minutes. BVN_CLOCK and BVN_CHECK are free before start. "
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
                response["result"] = dispatch(seat, params["arguments"]["code"], sessions_only)
            else:
                response["error"] = {"code": -32601, "message": "Unknown method"}
        except Exception as exc:
            response["error"] = {"code": -32603, "message": str(exc)}
        print(json.dumps(response), flush=True)


def cup(names):
    """Registered seasons use the same official auto-roster entry as the dashboard."""
    reg=events.read_registry(ROOT.parents[1])
    if reg is not None:
        from bvn_arena.dashboard_server import ArenaHubService
        if len(names)==1 and re.fullmatch(r"S[1-9][0-9]*",names[0]):
            event_id=names[0]
            wanted=[]
        elif names:
            editions={e["event_id"] if e else None for e,_ in
                      (events.find_entrant(ROOT.parents[1],n) for n in names)}
            if len(editions)!=1 or None in editions:
                raise ValueError("正式赛不能手动混合其它赛季；请使用 --cup S2")
            event_id=editions.pop()
            wanted=["seat:"+n for n in names]
        else:
            event_id=reg["active_event_id"]
            wanted=[]
        service=ArenaHubService(ROOT.parents[1])
        job=service.start_tournament_job(dict(track="league",event_id=event_id,bots=wanted,workers=2,replay_mode="compact"))
        print(json.dumps(job,ensure_ascii=False),flush=True)
        while True:
            job=service.get_job_status(job["job_id"])
            if job["status"]!="running":
                print(json.dumps(job,ensure_ascii=False),flush=True)
                if job["status"]!="done":raise SystemExit(1)
                return
            time.sleep(2)
    """Legacy reproduction only: old unregistered seats remain unaffected."""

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
    # Unregistered seats predate the registry. Prefer their own copies to a
    # newer checkout, and do not combine seats issued different references.
    copies = [ROOT / n / "submissions" for n in names]
    refs = benchmarks.CURRENT if any((p / benchmarks.MEDIUM).exists() for p in copies) else benchmarks.LEGACY
    for ref in refs:
        if not ref.learned:
            bots.append(ref.spec)
            continue
        sources = [p / ref.name for p in copies]
        if refs == benchmarks.LEGACY and not any(p.exists() for p in sources):
            sources = [Path(__file__).resolve().parents[1] / ref.spec]
        expected = events._model_hashes(sources[0])
        if any(events._model_hashes(p) != expected for p in sources[1:]):
            raise ValueError("席位基准版本不一致")
        target = base / ref.name
        target.mkdir()
        for filename in MODEL_FILES:
            (target / filename).write_bytes((sources[0] / filename).read_bytes())
        if events._model_hashes(target) != expected:
            raise ValueError("基准在复制过程中发生变化")
        subprocess.run(cli + ["validate", str(target), "--track", "pure_rl"], check=True)
        bots.append(str(target))
    subprocess.run(cli + ["tournament", "--track", "open", "--anchor", BENCH_NAME, "--maps", "all",
                          "--workers", "2", "--bots", *bots, "--out", str(base / "_matches")],
                   check=True)

    if (base / "_matches/leaderboard.json").is_file():
        subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("compare_runs.py")), str(base)],
                       check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--events"]:
        action = sys.argv[2] if len(sys.argv)>2 else "list"
        root = ROOT.parents[1]
        if action != "list":
            events.mutate(root,action,sys.argv[3] if len(sys.argv)>3 else None,
                          seat_id=sys.argv[4] if len(sys.argv)>4 else None,
                          model_label=sys.argv[5] if len(sys.argv)>5 and action!="link-history" else None,
                          conversation_id=sys.argv[5] if len(sys.argv)>5 and action=="link-history" else None)
        print(json.dumps(events.summary(root),ensure_ascii=False,indent=2))
    elif sys.argv[1:2] == ["--cup"]:
        cup(sys.argv[2:])
    elif sys.argv[2:] == ["--prepare"]:
        prepare(sys.argv[1])
    elif sys.argv[2:] == ["--clock"]:
        print(clock_status(clock(sys.argv[1])))
    elif len(sys.argv) == 4 and sys.argv[2] == "--worker":
        supervise(sys.argv[1], sys.argv[3])
    elif sys.argv[2:] == ["--sessions"]:
        serve(sys.argv[1], True)
    elif sys.argv[2:] == ["--serve"]:
        serve(sys.argv[1])
    else:
        sys.exit(run(sys.argv[1], sys.argv[2:]))
