"""Read host-issued seat clocks and data-only telemetry. Never import entrant code."""
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time

from .budget import verify_training_receipt
from . import event_registry as events
from . import training_insights


def regular(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def directory(path):
    return not path.is_symlink() and not getattr(path, "is_junction", lambda: False)() and path.is_dir()


def read_json(path):
    if not regular(path) or path.stat().st_size > 16_000_000:
        raise ValueError("文件缺失或不符合格式")
    obj = json.loads(path.read_text("utf8"))
    if not isinstance(obj, dict):
        raise ValueError("无效记录")
    json.dumps(obj, allow_nan=False)
    return obj


def seats(root, event_id=None, *, all_events=False):
    base = root / "results/seats"
    event = None if all_events else events.resolve_event(root,event_id)
    if event is not None:
        for name, entry in event["entrants"].items():
            if events.is_qa(name) or entry["state"] != "created" or not regular(base/(name+".id")) or not directory(base/name):
                continue
            clock = base/(name+".clock.json")
            if not clock.exists():
                yield base/name, None
                continue
            try:
                record=read_json(clock)
                left=min(record["deadline"]-time.time(),record["end_tick"]-time.monotonic())
                yield base/name, max(0,math.ceil(left))
            except (OSError,KeyError,TypeError,ValueError):
                continue
        return
    for clock in sorted(base.glob("*.clock.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        name = clock.name.removesuffix(".clock.json")
        if not re.fullmatch("[a-z][a-z0-9_]{0,23}", name) or name.startswith("qa_"):
            continue
        if not regular(base/(name+".id")) or not directory(base/name):
            continue
        try:
            record = read_json(clock)
            left = min(record["deadline"] - time.time(), record["end_tick"] - time.monotonic())
            yield base/name, max(0, math.ceil(left))
        except (OSError, KeyError, TypeError, ValueError):
            continue


def freeze(root, work, data_dir):
    """Content-addressed copy of just the three submission files after lockout."""
    folder = work/"submissions"/work.name
    if not directory(work/"submissions") or not directory(folder):
        raise ValueError("未找到同名提交")
    files = [folder/n for n in ("manifest.json", "training_receipt.json", "policy.onnx")]
    if not all(regular(f) for f in files):
        raise ValueError("提交文件不完整或含链接")
    manifest = read_json(files[0])
    if (manifest.get("name"), manifest.get("type"), manifest.get("model_path")) != (work.name, "onnx", "policy.onnx"):
        raise ValueError("提交名或 ONNX 路径不符合要求")
    digest = hashlib.sha256()
    for f in files:
        with f.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    cache = root/"results"/"frozen_entrants"/work.name
    target = cache/digest.hexdigest()
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp)/work.name
            stage.mkdir()
            for f in files:
                (stage/f.name).write_bytes(f.read_bytes())
            verify_training_receipt(str(stage), data_dir=data_dir)
            try:
                stage.rename(target)
            except FileExistsError:
                pass
    rec = verify_training_receipt(str(target), data_dir=data_dir)
    event, entry = events.find_entrant(root,work.name)
    if entry:
        events.assert_assets(root,event,data_dir)
        kit_path=root/"results"/"seats"/(work.name+".kit.zip")
        if not kit_path.exists(): kit_path=root/"results"/"seats"/"kit.zip"
        if events._digest(kit_path)!=event["kit_sha256"]:
            raise ValueError("席位训练包与赛事不一致")
        if events._model_hashes(work/"submissions"/events.STRONG)!=event["strong_benchmark"]:
            raise ValueError("参赛席位的冻结基准已改变")
        if entry.get("frozen_submission") and events._model_hashes(target)!=entry["frozen_submission"]:
            raise ValueError("已冻结的提交不能替换")
        claimed=(rec.get("meta") or {}).get("kit_sha256") or rec.get("kit_sha256")
        if claimed and claimed!=event["kit_sha256"]:
            raise ValueError("训练收据的公开包摘要不一致")
    return target, manifest, rec


def probe_summary(results):
    path = results/"probe.json"
    try:
        if not directory(results) or not regular(path) or path.stat().st_size > 4_000_000:
            return []
        rows = json.loads(path.read_bytes())
        report = {}
        for r in rows:
            key = (r["test"],r["fighter"],int(r["qi"]))
            if key[0] not in ("barrage","pressure","guard","meter") or key[1] not in ("ichigo","naruto","sasuke","uryuu"):
                return []
            item = report.setdefault(key,dict(test=key[0],fighter=key[1],qi=key[2],games=0,wins=0,
                                               net=0.,blocks=0,wake_hit=0,wake=0,slipped=0,shots=0))
            item["games"] += 1
            item["wins"] += r["winner"] == r["side"]+1
            item["net"] += float(r["dealt"])-float(r["received"])
            for name in ("blocks","wake_hit","wake","slipped","shots"):
                item[name] += int(r["stats"][name])
        output = list(report.values())
        json.dumps(output, allow_nan=False)
        return output
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return []


def branch_summary(results, final, history):
    """Trace self-reported branches without loading weights or following paths in receipts."""
    records, stages = {}, {}
    missing = False
    names = {h["name"] for h in history}

    def collect(r):
        meta = r.get("meta") or {}
        key = meta.get("policy_pt_sha256")
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
            return None
        parent = meta.get("init_checkpoint_sha256")
        if parent is not None and (not isinstance(parent, str) or not re.fullmatch("[a-f0-9]{64}", parent)):
            raise ValueError("invalid checkpoint hash")
        args = meta.get("training_args") or {}
        label = Path(str(args.get("artifacts_dir") or "")).name[:128]
        # A copied export or a different decoding manifest is still the same training work.
        if key not in records:
            n = training_insights.number
            records[key] = dict(name=label or str(r.get("bot_name",""))[:128], parent=parent,
                                steps=n(r["total_env_steps"]), seconds=n(r["wall_seconds"]),
                                episodes=n(r.get("total_episodes",0)), updates=n(meta.get("completed_updates",0)),
                                agents=n(meta.get("effective_agent_steps",0)), seed=str(r.get("seed",""))[:24])
            if label in names:
                stages[label] = meta
        return key

    root = collect(final)
    if not root or not directory(results):
        return {}
    candidates = []
    for folder in results.iterdir():
        if not directory(folder):
            continue
        candidates.append(folder)
        for child in folder.iterdir():
            if directory(child):
                candidates.append(child)
            if len(candidates) >= 256:
                break
        if len(candidates) >= 256:
            missing = True
            break
    remaining = 48_000_000
    for folder in candidates:
        path = folder/"training_receipt.json"
        if not regular(path):
            continue
        try:
            remaining -= path.stat().st_size
            if remaining < 0:
                missing = True
                break
            collect(read_json(path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
            missing = True
    chain = []
    link = root
    while link and link in records and link not in chain:
        chain.append(link)
        link = records[link]["parent"]
    complete = not link
    for run in history:
        if not run["insights"] and run["name"] in stages:
            run["insights"] = training_insights.training(stages[run["name"]])
            run["from_receipt"] = True
    rows = []
    for key in [*reversed(chain), *(k for k in records if k not in chain)]:
        r = records[key]
        rows.append(dict(r, inherited=key in chain, checkpoint=key[:12],
                         parent=(r["parent"] or "")[:12]))
    def total(items):
        return {key: round(sum(r[key] for r in items), 2)
                for key in ("steps","seconds","episodes","updates","agents")}
    return dict(rows=rows, complete=complete, partial=missing,
                inherited=total([records[k] for k in chain]), observed=total(rows))


def telemetry(work, rec):
    meta = rec.get("meta") or {}
    results = work/"results"
    logs, parent = [], None
    if directory(results):
        for d in results.iterdir():
            if not directory(d):
                continue
            log = d/"train_metrics.jsonl"
            if regular(log):
                logs.append(log)
            if meta.get("init_checkpoint_sha256") and regular(d/"policy.pt") and regular(d/"training_receipt.json"):
                with (d/"policy.pt").open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() == meta["init_checkpoint_sha256"]:
                        prior = read_json(d/"training_receipt.json")
                        if prior.get("bot_name") == work.name:
                            parent = prior
    history = []
    for log in sorted(logs, key=lambda f: f.stat().st_mtime)[-24:]:
        points, last = [], {}
        with log.open("rb") as src:
            src.seek(max(0, log.stat().st_size-12_000_000))
            for line in src:
                try:
                    row = json.loads(line)
                    step = int(row.get("cum_steps", row.get("total_env_steps")))
                    wr = float(row["recent_wr"])
                    if math.isfinite(wr):
                        points.append(dict(env_steps=step, p1_win_rate=wr))
                        last = row
                except (ValueError, TypeError, AttributeError, KeyError):
                    continue
        if points:
            history.append(dict(name=log.parent.name, insights=training_insights.training(last), curve=points[::max(1,len(points)//160)],
                                last={k:last[k] for k in ("stage","sps","recent_wr","lr","ent_coef","kl",
                                     "signals","recent_unresolved","decision_frames","per_fighter_wr","plan","cum_steps",
                                     "total_env_steps","completed_updates","cum_updates","total_episodes") if k in last}))
    steps = meta.get("cumulative_env_steps", rec.get("total_env_steps", 0))
    wall = meta.get("cumulative_wall_seconds", rec.get("wall_seconds", 0))
    episodes = meta.get("cumulative_episodes", rec.get("total_episodes", 0))
    updates = meta.get("cumulative_updates", meta.get("completed_updates", 0))
    if parent:
        if not meta.get("cumulative_env_steps"):
            steps += parent["total_env_steps"]
            wall += parent["wall_seconds"]
        if not meta.get("cumulative_episodes"):
            episodes += parent["total_episodes"]
        if not meta.get("cumulative_updates"):
            updates += parent["meta"]["completed_updates"]
    notes = ""
    folder = work/"submissions"/work.name
    if directory(work/"submissions") and directory(folder):
        for filename in ("REPORT.md","NOTES.md","README.md"):
            path = folder/filename
            if regular(path):
                with path.open("rb") as stream:
                    notes = stream.read(65536).decode("utf8", "replace")
                break
    try:
        branches = branch_summary(results, rec, history)
    except (ValueError, OSError, TypeError, AttributeError, KeyError, RecursionError, OverflowError):
        branches = {}
    if branches.get("complete"):
        chain = branches["inherited"]
        episodes = meta.get("cumulative_episodes", chain["episodes"] or episodes)
        updates = meta.get("cumulative_updates", chain["updates"] or updates)
        steps = meta.get("cumulative_env_steps", chain["steps"])
        wall = meta.get("cumulative_wall_seconds", chain["seconds"])
    diagnostics = {}
    if directory(results):
        try:
            diagnostics = training_insights.evaluation(read_json(results/"diagnostics.json"))
        except (OSError, ValueError, AttributeError, TypeError, KeyError, OverflowError, RecursionError):
            pass
    return dict(branches=branches, insights=training_insights.training(meta), diagnostics=diagnostics,
                probes=probe_summary(results), history=history, steps=steps, seconds=round(wall,2), episodes=episodes, updates=updates,
                last_steps=rec.get("total_env_steps"), last_seconds=rec.get("wall_seconds"),
                notes=notes, meta=meta, hash=rec.get("model_sha256"), seed=rec.get("seed"), envs=rec.get("num_envs"))


def catalog(root, data_dir, event_id=None):
    for work, left in seats(root,event_id):
        event, identity = events.find_entrant(root,work.name)
        entry = dict(name=work.name, left=left or 0, status="尚未开始" if left is None else "计时中" if left else "已截止", ready=False, league_eligible=False)
        if identity:
            entry.update(event_id=event["event_id"],harness=identity["harness"],model_label=identity.get("model_label"),model_label_source=identity.get("model_label_source"))
        rec = {}
        if left == 0:
            try:
                _, manifest, rec = freeze(root, work, data_dir)
                entry.update(ready=True, league_eligible=True, deterministic=manifest.get("deterministic"), arch=manifest.get("arch","onnx"), status="已交卷")
            except (ValueError, OSError, TypeError, KeyError) as exc:
                entry["status"] = str(exc)
        try:
            entry.update(telemetry(work, rec))
            json.dumps(entry, allow_nan=False)
        except (ValueError, OSError, TypeError, AttributeError, KeyError):
            entry.update(history=[], notes="", meta={})
        yield entry
