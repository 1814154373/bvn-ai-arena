"""Host-only season catalog.  A season is not a seat, session, or tournament job."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import re
import tempfile
import time
from datetime import datetime, timezone
from zipfile import ZipFile
from pathlib import PurePosixPath

from .benchmarks import MEDIUM, STRONG, frozen_models, lineup, verify_names

SCHEMA = 1
MODEL_FILES = ("manifest.json", "policy.onnx", "training_receipt.json")



def _now():
    return datetime.now(timezone.utc).isoformat()


def _root(root):
    return Path(root) / "results" / "events"


def _season_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"S[1-9][0-9]{0,5}", value):
        raise ValueError("赛事编号必须为 S1、S2、S3……")
    return value


def _seat_id(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,23}", value)
            or value in (MEDIUM, STRONG)):
        raise ValueError("无效席位")
    return value


def _run_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w-]{1,120}", value) or value.startswith("_"):
        raise ValueError("无效赛事记录")
    return value


def _digest(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError(f"缺少可冻结的文件: {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _source_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _stable_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False).encode("utf8")).hexdigest()


def read_registry(root):
    path = _root(root) / "registry.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text("utf8"))
    if raw.get("schema") != SCHEMA or not isinstance(raw.get("events"), dict):
        raise ValueError("赛事注册表格式不支持")
    return raw


@contextmanager
def _locked(root):
    base = _root(root)
    base.mkdir(parents=True, exist_ok=True)
    with (base / "registry.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


@contextmanager
def run_lease(root,run_id):
    """Nonblocking OS lock, shared by desktop and CLI. Released on process exit."""
    folder=_root(root)/"run-locks"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(_run_id(run_id)+".lock")).open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("该赛事已经由另一客户端裁判执行，不能并行恢复") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=="nt":
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)


def _save(root, reg):
    base = _root(root)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=base,
                                     prefix=".registry-", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        json.dump(reg, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(base / "registry.json")


def _data_signature(root, data_dir=None):
    from . import _bvn_core
    from .budget import compute_ruleset_fingerprint
    from .constants import competition_rules
    d = Path(data_dir) if data_dir is not None else Path(root) / "data"
    # Do not publish private map identities. Only a digest of the whole host rule data.
    files = {p.relative_to(d).as_posix(): _source_digest(p)
             for p in sorted(d.rglob("*.json")) if p.is_file()}
    code_dir = Path(__file__).parent
    return dict(ruleset=competition_rules(d)["ruleset_id"],
                ruleset_fingerprint=compute_ruleset_fingerprint(d),
                kernel_sha256=_bvn_core.KERNEL_SHA256,
                organizer_data_sha256=_stable_digest(files),
                scripted_baseline_sha256=_source_digest(code_dir / "baselines.py"),
                bot_interface_sha256=_source_digest(code_dir / "bot_api.py"),
                adjudicator_sha256=_stable_digest({n:_source_digest(code_dir/n) for n in
                    ("arena.py","scoring.py","budget.py","bot_api.py","_bot_worker.py","env.py","constants.py","replay.py")}))


def _runtime_signature(root):
    base = Path(root)/"results"/"seats"/"runtime"/"Lib"/"site-packages"/"bvn_arena"
    binaries = sorted(base.glob("_bvn_core*.pyd"))
    if len(binaries) != 1:
        raise ValueError("请先构建隔离参赛运行时")
    return {"kernel_binary":_digest(binaries[0]),
            "baseline_source":_source_digest(base/"baselines.py"),
            "interface_source":_source_digest(base/"bot_api.py"),
            "judge_training_sources":_stable_digest({n:_source_digest(base/n) for n in
                    ("arena.py","scoring.py","budget.py","bot_api.py","_bot_worker.py","env.py","constants.py","replay.py")})}


def _model_hashes(folder):
    folder=Path(folder)
    if not folder.is_dir() or folder.is_symlink() or getattr(folder,"is_junction",lambda:False)():
        raise ValueError("模型目录必须是真实独立目录")
    return {name: _digest(folder / name) for name in MODEL_FILES}


def _board(root, run_id):
    folder = Path(root) / "results" / _run_id(run_id)
    nested = folder / "_matches" / "leaderboard.json"
    return nested if nested.is_file() else folder / "leaderboard.json"




def season_config(kit):
    with ZipFile(kit) as archive:
        tools = {name:hashlib.sha256(archive.read(name)).hexdigest()
                 for name in archive.namelist() if name.startswith("starter_kit/") and name.endswith(".py")}
    gpu = None
    try:
        info = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"], capture_output=True, timeout=4, text=True,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if info.returncode == 0:
            gpu = info.stdout.strip()
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        pass
    return dict(training_seconds=2700, cpu=platform.processor() or platform.machine(),
                logical_cpus=os.cpu_count(), gpu=gpu, python=sys.version.split()[0],
                trainer_sha256=_stable_digest(tools), tools=tools, maps="all", seeds=1, elo_k=16)


def _prepare_event(root, event_id, data_dir=None, *, history=None):
    """Pin the public kit and each learned opponent before a season accepts seats."""
    from .budget import verify_training_receipt
    root = Path(root)
    seats = root / "results" / "seats"
    latest = seats / "session-kit.zip"
    kit = seats / "kit.zip" if history else latest if latest.is_file() else seats / "kit.zip"
    kit_hash = _digest(kit)
    with ZipFile(kit) as archive:
        entries=archive.namelist()
        dual = not history and "python/bvn_arena/benchmarks.py" in entries
        if (len(entries)!=len(set(entries)) or archive.testzip() or
            not {"starter_kit/AGENT_PROMPT_TEMPLATE.md","starter_kit/SPEC.md"}.issubset(entries) or
            any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n or ":" in n or
                n.startswith("data/maps/hidden/") for n in entries)):
            raise ValueError("公开训练包无效或含禁止路径")
    if history and kit_hash != history[3]:
        raise ValueError("S1 历史公开训练包不匹配")
    sig = _data_signature(root, data_dir)
    # Historical baseline bytes are taken from the actual archived seat copies,
    # never retroactively from a current checkout (which may normalize EOL).
    source = (seats / sorted(history[1])[0] / "submissions" / STRONG
              if history else root / "submissions" / STRONG)
    bench = _model_hashes(source)
    verify_training_receipt(str(source), data_dir=data_dir or root/"data")
    sources = {STRONG: source}
    medium = root / "submissions" / MEDIUM
    if not history and not dual and medium.exists():
        raise ValueError("训练包仍为旧三档，请先更新 session-kit.zip 再建赛")
    if dual:
        verify_names(source, STRONG)
        medium_hashes = _model_hashes(medium)
        verify_names(medium, MEDIUM)
        verify_training_receipt(str(medium), data_dir=data_dir or root/"data")
        if medium_hashes["policy.onnx"] == bench["policy.onnx"]:
            raise ValueError("中级和强基准不能使用相同权重")
        sources[MEDIUM] = medium
    if history:
        board = history[0]
        if any(board.get(k) != sig[k] for k in ("ruleset", "ruleset_fingerprint","kernel_sha256")):
            raise ValueError("现行内核与已知 S1 不同，不能把现行版本冒充 S1")
        for seat_id in history[1]:
            old = seats / seat_id / "submissions" / STRONG
            if _model_hashes(old) != bench:
                raise ValueError("S1 强基准不匹配历史冻结证据")
    event = dict(event_id=event_id, created_at=_now(), config=None if history else season_config(kit), registration="sealed" if history else "open", legacy_history=bool(history),
                 kit_sha256=kit_hash, strong_benchmark=bench, runtime_signature=_runtime_signature(root), entrants={}, runs={},
                 baseline_note="三档基准按赛事冻结；旧公开头对头未使用这些基准。" if history else "",
                 **sig)
    if dual:
        event.update(medium_benchmark=medium_hashes,
                     baseline_note="初级 COM_Hell · 中级 S2 原强基准 · 强基准 Strong V5 Dual 10（Elo 0 分）")
    if history:
        # No evidence of an identical executable scoring/controller source tree.
        # Keep the proven historical scoreboard read-only, not a new-version rematch.
        event["adjudicator_sha256"]=None
        event["entrants"] = history[1]
        event["runs"] = {history[2]["tournament_id"]:history[2]}
    final = _root(root) / event_id
    if final.exists():
        raise ValueError("赛事资产目录已存在，拒绝覆盖")
    # The stage name is private. Publish a completed directory only once.
    with tempfile.TemporaryDirectory(dir=_root(root), prefix=".stage-") as tmp:
        stage = Path(tmp) / event_id
        stage.mkdir()
        (stage / "kit.zip").write_bytes(kit.read_bytes())
        for role, src in sources.items():
            dst = stage / role
            dst.mkdir()
            for name in MODEL_FILES:
                (dst/name).write_bytes((src/name).read_bytes())
        assert_models(stage, event)
        if _digest(stage/"kit.zip") != kit_hash:
            raise ValueError("赛事冻结资产出现并发变化")
        stage.rename(final)
    return event


def initialize(root, data_dir=None):
    with _locked(root):
        existing = read_registry(root)
        if existing is not None:
            return existing
        from .event_legacy import historical
        history = historical(root)
        event = _prepare_event(root, "S1", data_dir, history=history)
        reg = dict(schema=SCHEMA, active_event_id="S1", events={"S1":event})
        _save(root, reg)
        return reg


def _withdraw_unstarted(root,event,reason):
    """Under the registry lock, keep a durable withdrawal; never delete a clock or seat."""
    base=Path(root)/"results"/"seats"
    for sid,entrant in event["entrants"].items():
        if entrant["state"]=="created" and not (base/(sid+".clock.json")).is_file():
            entrant["state"]="withdrawn"
            entrant["withdrawn_at"]=_now()
            entrant["withdrawn_reason"]=reason


def mutate(root, action, event_id=None, *, data_dir=None, seat_id=None, model_label=None,
           model_version=None, conversation_id=None):
    if action == "init":
        return initialize(root, data_dir)
    with _locked(root):
        reg = read_registry(root)
        if reg is None:
            raise ValueError("请先初始化 S1（主办方赛事管理）")
        events = reg["events"]
        if action == "create":
            expected = "S" + str(max(int(k[1:]) for k in events)+1)
            event_id = _season_id(event_id or expected)
            if event_id != expected:
                raise ValueError(f"下一届应为 {expected}")
            events[event_id] = _prepare_event(root,event_id,data_dir)
            reg["active_event_id"] = event_id
        elif action in ("activate","close","label","link-history","archive"):
            event_id = _season_id(event_id)
            if event_id not in events:
                raise ValueError("赛事不存在")
            e = events[event_id]
            if action == "archive":
                if e.get("legacy_history") or e.get("archived_at"):
                    raise ValueError("该届已经归档")
                finals = [r for r in e["runs"].values() if r["kind"]=="league"]
                if not finals or any(r["status"]!="finished" for r in finals):
                    raise ValueError("须在总赛完成后归档")
                for run in finals:
                    validate_board(root, run["tournament_id"])
                e["archived_at"] = _now()
            elif action == "activate":
                if e["registration"] != "open":
                    raise ValueError("赛事已封存，不能重新报名")
                reg["active_event_id"] = event_id
            elif action == "close":
                if any(x["state"]=="pending" and not is_qa(x["seat_id"]) for x in e["entrants"].values()):
                    raise ValueError("仍有席位准备中，请稍后封存")
                _withdraw_unstarted(root,e,"organizer_sealed_before_start")
                e["registration"] = "sealed"
            elif action=="link-history":
                # The organizer can append verified local conversation IDs without committing
                # them to Git or changing historical models, labels, clocks, or scores.
                entrant=e["entrants"].get(_seat_id(seat_id))
                if event_id!="S1" or not entrant or entrant["model_label_source"]!="operator_verified_history":
                    raise ValueError("仅可为已核验第一届补登记历史会话ID")
                if not isinstance(conversation_id,str) or not re.fullmatch(r"(?:session-)?[0-9a-f-]{36}",conversation_id):
                    raise ValueError("会话 ID 格式不正确")
                if entrant.get("conversation_id") and entrant["conversation_id"]!=conversation_id:
                    raise ValueError("历史会话 ID 已登记")
                entrant["conversation_id"]=conversation_id
                entrant["conversation_id_source"]="operator_verified_history"
            else:
                entrant = e["entrants"].get(_seat_id(seat_id))
                if entrant is None:
                    raise ValueError("该席位不属于此届")
                if e["runs"] or e["registration"] != "open":
                    raise ValueError("已封存的赛事身份不可改写")
                values = {"model_label":model_label,"model_version":model_version,
                          "conversation_id":conversation_id}
                if any(v is not None and (not isinstance(v,str) or not v.strip()
                        or len(v)>200 or any(ord(c)<32 for c in v)) for v in values.values()):
                    raise ValueError("身份元数据格式不正确")
                entrant.update({k:v for k,v in values.items() if v is not None})
                entrant["model_label_source"] = "operator_declared"
                if conversation_id is not None:entrant["conversation_id_source"]="operator_declared"
        else:
            raise ValueError("未知赛事指令")
        _save(root,reg)
        return reg


def resolve_event(root, event_id=None):
    reg = read_registry(root)
    if reg is None:
        if event_id:
            raise ValueError("尚未初始化赛事")
        return None
    selected = _season_id(event_id) if event_id else reg["active_event_id"]
    if selected not in reg["events"]:
        raise ValueError("赛事不存在")
    return reg["events"][selected]


def find_entrant(root, seat_id):
    reg = read_registry(root)
    if reg is not None:
        for event in reg["events"].values():
            entrant = event["entrants"].get(seat_id)
            if entrant is not None:
                return event, entrant
    return None, None


def is_qa(name):
    return name == "qa" or name.startswith("qa_")


def reserve_entrant(root, seat_id, harness):
    if is_qa(seat_id) or is_qa(harness):
        raise ValueError("QA 席位只允许在独立测试环境中使用专用测试代号")
    _seat_id(seat_id)
    _seat_id(harness)
    with _locked(root):
        reg = read_registry(root)
        if reg is None:
            raise ValueError("主办方尚未初始化赛事，请先初始化 S1/创建新赛事")
        event = reg["events"][reg["active_event_id"]]
        if event["registration"] != "open":
            raise ValueError("当前赛事已封存，请主办方创建或激活下一届")
        if any(seat_id in e["entrants"] for e in reg["events"].values()):
            raise ValueError("席位重复")
        assert_assets(root,event)
        entry = dict(event_id=event["event_id"],seat_id=seat_id,harness=harness,
                     model_label=None,model_label_source="unknown",created_at=_now(),state="pending")
        event["entrants"][seat_id] = entry
        _save(root, reg)
        return event


def set_entrant_state(root, seat_id, status):
    if status not in ("created","failed"):
        raise ValueError("无效席位状态")
    with _locked(root):
        reg = read_registry(root)
        if reg is None:
            raise ValueError("赛事未初始化")
        for e in reg["events"].values():
            item=e["entrants"].get(seat_id)
            if item:
                if item["state"] != "pending":
                    raise ValueError("席位状态已确定")
                item["state"]=status
                _save(root,reg)
                return
        raise ValueError("席位尚未登记")


def assert_models(folder, event):
    for name, expected in frozen_models(event).items():
        if _model_hashes(Path(folder) / name) != expected:
            raise ValueError(f"赛事基准摘要不符 · {name}")


def assert_assets(root, event, data_dir=None):
    final = _root(root)/_season_id(event["event_id"])
    if _digest(final/"kit.zip") != event["kit_sha256"]:
        raise ValueError("赛事公开包摘要不符")
    assert_models(final,event)
    if _runtime_signature(root) != event["runtime_signature"]:
        raise ValueError("共享参赛运行时与本届冻结版本不符；不能静默更换")
    current = _data_signature(root,data_dir)
    if any(current[k] != event[k] for k in current if not (event.get("legacy_history") and k=="adjudicator_sha256")):
        raise ValueError("此赛事规则、内核或脚本基准与当前运行时不同；请使用对应版本")
    return final


def season_assets(root, seat_id):
    event, entry = find_entrant(root,seat_id)
    if not entry:
        return None
    return assert_assets(root,event)


def event_of_run(root, run_id):
    reg = read_registry(root)
    if reg is not None:
        for event in reg["events"].values():
            if run_id in event["runs"]:
                return event["event_id"]
    return None


def bind_run(root,event_id,run_id,seat_ids,hashes,request=None):
    _run_id(run_id)
    with _locked(root):
        reg=read_registry(root)
        if reg is None:
            raise ValueError("赛事未初始化")
        event=reg["events"][_season_id(event_id)]
        if any(run_id in e["runs"] for e in reg["events"].values()):
            raise ValueError("赛事记录ID已存在")
        if event.get("legacy_history"):
            raise ValueError("S1 为历史公开对抗，只读保留；不能用新裁判冒充旧届重赛")
        if any(e["state"]=="pending" and not is_qa(e["seat_id"]) for e in event["entrants"].values()):
            raise ValueError("仍有新席位正在准备，请稍后再开赛")
        _withdraw_unstarted(root,event,"tournament_sealed_before_start")
        for sid,e in event["entrants"].items():
            if e["state"]=="created" and not is_qa(sid):
                clock=Path(root)/"results"/"seats"/(sid+".clock.json")
                if not clock.is_file():
                    continue  # prepared but never started; excluded, not counted
                record=json.loads(clock.read_text("utf8"))
                if min(record["deadline"]-time.time(),record["end_tick"]-time.monotonic())>0:
                    raise ValueError(f"席位 {sid} 仍在训练")
        if any(r["kind"]=="league" for r in event["runs"].values()):
            raise ValueError("本届已有总赛，不能另起榜；中止时请恢复原赛")
        if not seat_ids or len(seat_ids)!=len(set(seat_ids)) or set(seat_ids)!=set(hashes):
            raise ValueError("无有效的唯一参赛名单")
        occupied = {model["policy.onnx"] for model in frozen_models(event).values()}
        for sid in seat_ids:
            e=event["entrants"].get(sid)
            if not e or is_qa(sid) or e["state"] != "created":
                raise ValueError("名单包含异届或无效席位")
            if e.get("frozen_submission") and e["frozen_submission"]!=hashes[sid]:
                raise ValueError("已冻结提交不可替换")
            if "medium_benchmark" in event and hashes[sid]["policy.onnx"] in occupied:
                raise ValueError("参赛模型与本届基准或其他选手权重重复")
            occupied.add(hashes[sid]["policy.onnx"])
            e["frozen_submission"]=hashes[sid]
            e["frozen_model_sha256"]=hashes[sid]["policy.onnx"]
        event["registration"]="sealed"
        event["runs"][run_id]=dict(tournament_id=run_id,event_id=event_id,kind="league",
                                   roster=list(seat_ids),status="registered",created_at=_now(),request=request)
        _save(root,reg)
        return event["runs"][run_id]


def finish_run(root,event_id,run_id):
    """Lock a completed leaderboard hash; existing archive bytes are not rewritten."""
    with _locked(root):
        reg=read_registry(root)
        event=reg["events"][_season_id(event_id)]
        run=event["runs"][_run_id(run_id)]
        path=_board(root,run_id)
        if run.get("status")=="finished":
            validate_board(root,run_id)
            return
        board=json.loads(path.read_text("utf8"))
        if board.get("status")!="finished" or board.get("event_id")!=event_id:
            raise ValueError("未完成或非本届排行榜")
        members={x.get("name") for x in board.get("entrants",[])}
        refs = {item.name for item in lineup(event)}
        if members!=set(run["roster"])|refs or len(members)!=len(board.get("entrants",[])):
            raise ValueError("完成榜单未包含唯一冻结名单及三档基准")
        model_ids=members-refs
        if model_ids!=set(run["roster"]):
            raise ValueError("完成榜单出现赛事之外的选手")
        if "medium_benchmark" in event:
            specs = {x["name"]: x.get("spec") for x in board["entrants"]}
            if any(specs[b.name] != b.spec for b in lineup(event)):
                raise ValueError("总榜基准来源与本届不符")
            rows = board.get("leaderboard", [])
            ratings = {row.get("bot"): row.get("elo") for row in rows}
            if (set(ratings) != members or len(rows) != len(members)
                    or board.get("rating_system") != "elo" or board.get("elo_anchor") != STRONG
                    or ratings.get(STRONG) != 0):
                raise ValueError("总榜须包含全员，且强基准为 Elo 零点")
        run["leaderboard_sha256"]=_digest(path)
        run["matches_sha256"]=_digest(path.parent/"matches.jsonl.gz")
        run["status"]="finished"
        _save(root,reg)


def run_record(root,run_id):
    reg=read_registry(root)
    if reg:
        for event in reg["events"].values():
            if run_id in event["runs"]:
                return event["runs"][run_id]
    return None


def validate_board(root,run_id):
    run=run_record(root,run_id)
    if run and run["kind"]=="league" and (run.get("status")!="finished" or not run.get("leaderboard_sha256")):
        raise ValueError("赛事归档尚未完成核对，不计入正式榜单")
    if run and run.get("leaderboard_sha256"):
        path=_board(root,run_id)
        if _digest(path)!=run["leaderboard_sha256"]:
            raise ValueError("赛事归档排行榜摘要不匹配")
        if run.get("matches_sha256") and _digest(path.parent/"matches.jsonl.gz")!=run["matches_sha256"]:
            raise ValueError("赛事归档对局记录摘要不匹配")
    return run


def register_independent_study(root, event_id, run_id, *, display_name, model_labels):
    """Host-only import of a completed, independently replay-verified evaluation.

    This is not a league start or finish. It never mutates seats, season state,
    benchmark, original archive, or fixed league standings. The existing
    leaderboard and compact replays remain in their original directory.
    """
    root=Path(root).resolve()
    _season_id(event_id)
    folder=root/"results"/_run_id(run_id)
    if not folder.is_dir() or folder.resolve()!=folder or getattr(folder,"is_junction",lambda:False)():
        raise ValueError("Independent study must be a real archive directory")
    path=_board(root,run_id)
    board=json.loads(path.read_text("utf8"))
    proof=json.loads((folder/"postflight.json").read_text("utf8"))
    outcome=json.loads((folder/"postflight_status.json").read_text("utf8"))
    replay_audit=json.loads((folder/"replay_audit_status.json").read_text("utf8"))
    op=json.loads((folder/"operator_run.json").read_text("utf8"))
    if (outcome.get("stage")!="verified" or replay_audit.get("stage")!="finished"
            or replay_audit.get("errors")!=0 or board.get("status")!="finished"
            or board.get("track")!="pure_rl" or board.get("isolated_processes") is not True
            or board.get("official") is not True or board.get("event_id") not in (None,event_id)):
        raise ValueError("Independent study not fully verified")
    proven=proof["artifacts_sha"]
    for filename in ("leaderboard.json","matches.jsonl.gz"):
        if proven.get(str((path.parent/filename).relative_to(folder)))!=_digest(path.parent/filename):
            raise ValueError("Independent archive digest mismatch")
    if proven.get("operator_run.json")!=_digest(folder/"operator_run.json") or proven.get("replay_audit.jsonl")!=_digest(folder/"replay_audit.jsonl"):
        raise ValueError("Independent audit digest mismatch")
    entrants=board["entrants"]
    roster=[x["name"] for x in entrants]
    if len(roster)!=len(set(roster)) or set(model_labels)!=set(roster):
        raise ValueError("Each independent model must have one unique identity")
    if len(set(model_labels.values()))!=len(roster) or not isinstance(display_name,str) or not display_name:
        raise ValueError("Independent archive display identity missing or ambiguous")
    models={}
    for ent in entrants:
        model=Path(ent["spec"])
        tag=proof["models"].get(ent["name"])
        expected=op["models"][tag]
        if model.resolve()!=(folder/expected["frozen"]).resolve() or not model.resolve().is_relative_to(folder/"models"):
            raise ValueError("Independent model not in frozen roster")
        hashes=_model_hashes(model)
        if hashes!={k:v["sha256"] for k,v in expected["files"].items()}:
            raise ValueError("Independent model hash changed")
        models[ent["name"]]=hashes
    matches=board["matches"]
    if not matches or not (board["total_matches"]==len(matches)==proof["rounds"]==proof["replay_audit_count"]==replay_audit["rounds"]
                          and board["total_series"]==len(board["series"])==proof["series"]==replay_audit["done"]):
        raise ValueError("Independent study is incomplete")
    replay_hashes={}
    for m in matches:
        rel=m["replay_path"];replay=path.parent/rel
        if (rel in replay_hashes or not replay.resolve().is_relative_to(path.parent/"replays")
                or _digest(replay)!=m["replay_sha256"]):
            raise ValueError("Missing or changed replay in independent archive")
        replay_hashes[rel]=m["replay_sha256"]
    digest=hashlib.sha256()
    for rel,value in sorted(replay_hashes.items()):
        digest.update((rel+"\t"+value+"\n").encode("ascii"))
    if digest.hexdigest()!=proof["replays_manifest_hash"]:
        raise ValueError("Independent replay manifest differs from audit")
    with _locked(root):
        reg=read_registry(root)
        if not reg or event_id not in reg["events"]:
            raise ValueError("Season not found")
        event=reg["events"][event_id]
        for key in ("ruleset_fingerprint","kernel_sha256"):
            if event.get(key)!=board.get(key) or board.get(key)!=op["judge"].get(key):
                raise ValueError("Independent archive belongs to different rules")
        existing=next((e["runs"][run_id] for e in reg["events"].values() if run_id in e["runs"]),None)
        record=dict(tournament_id=run_id,event_id=event_id,kind="independent_study",status="finished",
                    display_name=display_name,model_labels=model_labels,roster=roster,model_sha256=models,
                    leaderboard_sha256=_digest(path),matches_sha256=_digest(path.parent/"matches.jsonl.gz"),
                    audit_sha256=_digest(folder/"postflight.json"),replay_manifest_sha256=digest.hexdigest(),
                    replay_manifest_file_sha256=_digest(folder/"replay_manifest.tsv"),
                    total_series=board["total_series"],total_matches=board["total_matches"])
        if existing is not None:
            if {k:v for k,v in existing.items() if k!="created_at"}!=record:
                raise ValueError("Conflicting archive registration")
            return existing
        record["created_at"]=_now()
        event["runs"][run_id]=record
        _save(root,reg)
        return record


def mark_run(root,event_id,run_id,status):
    if status not in ("error","aborted","running"):
        raise ValueError("无效赛事状态")
    with _locked(root):
        reg=read_registry(root);run=reg["events"][event_id]["runs"][run_id]
        if run["status"]!="finished":
            run["status"]=status
            _save(root,reg)


def _comparison_record(root,event, run, board):
    # A different map/character schedule, rules, or baseline anchor is a different group.
    # Old S1 public H2H intentionally remains its own unanchored cohort.
    semantic=dict(ruleset_fingerprint=board.get("ruleset_fingerprint"),kernel_sha256=board.get("kernel_sha256"),
                  maps=board.get("maps"),fighters=board.get("fighters"),seeds_per_pair=board.get("seeds_per_pair"),
                  rating_system=board.get("rating_system"),track=board.get("track"),obs_delay=board.get("obs_delay_frames"),
                  adjudicator=event.get("adjudicator_sha256"),anchor=board.get("anchor_bot") or (board.get("bt_stats") or {}).get("anchor"),
                  kind=run["kind"],benchmark=(event["strong_benchmark"] if run["kind"]=="league" else None),
                  scripted_baseline=(event["scripted_baseline_sha256"] if run["kind"]=="league" else None))
    if run["kind"] == "league" and "medium_benchmark" in event:
        semantic["medium_benchmark"] = event["medium_benchmark"]
    from .scoring import compute_tactical_profiles
    profiles = compute_tactical_profiles(board.get("matches", []), list(event["entrants"]))
    rows=[]
    for row in board.get("leaderboard",[]):
        entry=event["entrants"].get(row.get("bot"))
        if not entry:
            continue
        meta={}
        try:
            receipt=Path(root)/"results"/"seats"/entry["seat_id"]/"submissions"/entry["seat_id"]/"training_receipt.json"
            if _digest(receipt)==entry.get("frozen_submission",{}).get("training_receipt.json"):
                meta=json.loads(receipt.read_text("utf8")).get("meta") or {}
        except (OSError,ValueError,TypeError):
            pass
        verified=entry.get("verified_cumulative",{})
        rows.append({"seat_id":entry["seat_id"],"harness":entry["harness"],"model_label":entry.get("model_label"),
                     "model_version":entry.get("model_version"), "tactics":profiles[entry["seat_id"]],
                     **{k:row.get(k) for k in ("rank","elo","wins","losses","unresolved_series",
                         "per_fighter_wr","score_rate")},
                      "steps":row.get("training_env_steps"),"seconds":row.get("training_wall_sec"),
                     "steps_scope":"last_receipt_stage", "cumulative_steps":verified.get("steps",meta.get("cumulative_env_steps")),
                     "cumulative_seconds":verified.get("seconds",meta.get("cumulative_wall_seconds")),
                     "cumulative_scope":verified.get("scope","receipt_declared_not_inferred")})
    return dict(event_id=event["event_id"],tournament_id=run["tournament_id"],comparison_key=_stable_digest(semantic),
                ruleset_fingerprint=semantic["ruleset_fingerprint"],kernel_sha256=semantic["kernel_sha256"],
                elo_anchor=semantic["anchor"] or (STRONG if run["kind"]=="league" else None),rows=rows)


def lifecycle(root, event, runs):
    if any(r["status"]=="invalid_archive" for r in runs):
        return "归档异常"
    if event.get("legacy_history") or event.get("archived_at"):
        return "已归档"
    for run in runs:
        if run["kind"]=="league":
            if run["status"]=="finished":
                return "已结束"
            try:
                with run_lease(root,run["tournament_id"]):
                    return "待恢复"
            except ValueError:
                return "比赛中"
    from .seat_catalog import seats
    if any(left for _,left in seats(root,event["event_id"])):
        return "训练中"
    if event["registration"]=="sealed":
        return "等待比赛"
    return "报名中" if event["entrants"] else "筹备中"


def summary(root):
    reg=read_registry(root)
    if reg is None:
        return dict(active_event_id=None,events=[],comparison={"events":[]})
    events=[]; comparison=[]
    for event in reg["events"].values():
        runs=[]
        for run in event["runs"].values():
            item={k:v for k,v in run.items() if k!="request"}
            path=_board(root,run["tournament_id"])
            if run.get("status")=="finished" and not path.is_file():
                item["status"]="invalid_archive"
            if path.is_file():
                try:
                    if run.get("leaderboard_sha256") and _digest(path)!=run["leaderboard_sha256"]:
                        raise ValueError("榜单摘要不匹配")
                    board=json.loads(path.read_text("utf8"))
                    if run["kind"]=="league" and (run.get("status")!="finished" or not run.get("leaderboard_sha256")):
                        item["status"]="awaiting_verification" if board.get("status")=="finished" else run.get("status")
                    else:
                        item["status"]=board.get("status","unknown")
                        if item["status"]=="finished":
                            validate_board(root,run["tournament_id"])
                            if run["kind"]!="independent_study":
                                comparison.append(_comparison_record(root,event,run,board))
                except (OSError,ValueError,TypeError,KeyError,AttributeError):
                    # A partial write or damaged board must not hide every other season.
                    item["status"]="invalid_archive" if run.get("status")=="finished" else "awaiting_verification"
            runs.append(item)
        entries=[{k:v for k,v in e.items() if k!="conversation_id"} | {"status":e["state"]}
                 for e in event["entrants"].values() if not is_qa(e["seat_id"])]
        events.append({k:v for k,v in event.items() if k not in ("entrants","runs")} |
                      {"status":event["registration"],"phase":lifecycle(root,event,runs),"entrants":entries,"runs":runs})
    return dict(active_event_id=reg["active_event_id"],events=events,comparison={"events":comparison})
