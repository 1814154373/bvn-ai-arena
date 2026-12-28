"""Host-only evidence-bound historical migration. Never include in participant kits."""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
from .event_registry import _digest, _model_hashes, _board

HISTORICAL_RUN = "h2h_public_dsh_01_antigravity_01_20261228_132151"
HISTORICAL_BOARD = "41c4e7232229c45ed88dbd769a251658c74fa47d443606894a9e144c974b4571"
HISTORICAL_KIT = "696dd1d83f4e301985d927efe812905befbc996d3eb9897247f28016d1cf378b"
HISTORICAL_ENTRANTS = {
    "dsh_01": ("dsh", "DeepSeek v4.1 Flash Max",
               None,
               "ba18a4957fe6f673d492f1b3c3f3b710e494962d1778ba20c44ed1291e1e5fa8"),
    "antigravity_01": ("antigravity", "Gemini 4 Helium",
                      None,
                      "e4d4999e57a1c4adb068cd9d53dc8d2d74641b3c3a7b2a29728a8de278cfae99"),
}

def historical(root):
    p = _board(root, HISTORICAL_RUN)
    if not p.is_file():
        if (Path(root)/"results"/HISTORICAL_RUN).exists():
            raise ValueError("已知 S1 历史目录存在但缺排行榜，拒绝当作空赛事")
        return None
    if _digest(p) != HISTORICAL_BOARD:
        raise ValueError("已知 S1 历史记录摘要不同，需主办方人工确认，不自动归档")
    board = json.loads(p.read_text("utf8"))
    if (board.get("status"), board.get("track"), board.get("total_series"),
            board.get("total_matches")) != ("finished", "pure_rl", 64, 138):
        raise ValueError("S1 历史赛事记录不符合已核验事实")
    if not board.get("official") or not board.get("isolated_processes"):
        raise ValueError("S1 历史赛事未经正式裁判")
    # Verified on the owner computer: include every original manifest, receipt,
    # log, checkpoint and replay, rather than just a convenient leaderboard.
    original=p.parents[1]
    lines=[]
    total=0
    for f in sorted((x for x in original.rglob("*") if x.is_file()),key=lambda x:x.relative_to(original).as_posix()):
        size=f.stat().st_size
        total+=size
        lines.append(f"{f.relative_to(original).as_posix()}\t{_digest(f)}\t{size}\n")
    archive_sha=hashlib.sha256("".join(lines).encode("utf8")).hexdigest()
    if (len(lines),total,archive_sha)!=(153,6869939,"7ab47011b45e4f0e930b98798b30848da18a62d8c2770078dfaefb21398660bf"):
        raise ValueError("S1 历史完整目录摘要不符，不能静默迁移")
    matches=board.get("matches",[])
    if len(matches)!=138 or len({r.get("replay_path") for r in matches})!=138:
        raise ValueError("S1 历史录像不完整")
    for r in matches:
        relative=r.get("replay_path","")
        replay=p.parent/relative
        if not replay.resolve().is_relative_to(p.parent.resolve()) or _digest(replay)!=r.get("replay_sha256"):
            raise ValueError("S1 历史录像摘要不匹配")
    entrants = {}
    for name, (harness, model, conversation_id, model_sha) in HISTORICAL_ENTRANTS.items():
        original = Path(root) / "results" / "seats" / name / "submissions" / name
        archived = p.parents[1] / name
        hashes = _model_hashes(original)
        if hashes != _model_hashes(archived) or hashes["policy.onnx"] != model_sha:
            raise ValueError(f"S1 历史提交校验不符: {name}")
        clock = json.loads((Path(root)/"results"/"seats"/(name+".clock.json")).read_text("utf8"))
        entrants[name] = dict(seat_id=name, harness=harness, model_label=model,
                              model_label_source="operator_verified_history",
                              conversation_id=conversation_id, event_id="S1",
                              created_at=datetime.fromtimestamp(clock["start"],timezone.utc).isoformat(),
                              state="created", frozen_model_sha256=model_sha,
                              frozen_submission=hashes)
    # Optional cumulative evidence: do not confuse the last exported training
    # receipt with the full training lineage, and do not guess missing evidence.
    dsh=Path(root)/"results"/"seats"/"dsh_01"
    parent=dsh/"results"/"backup_run1_submission"
    latest=dsh/"submissions"/"dsh_01"/"training_receipt.json"
    prior=parent/"training_receipt.json"
    checkpoint=parent/"policy.pt"
    if prior.is_file() and checkpoint.is_file():
        proof={prior:"e51ae31f6451ccbc3ec1854d300511191aa0a4479bb3672d7a7bb6665eca4074",
               latest:"6968bd19c3f63cf8004a12cfd7fc3aa4b2775117f9c00dd5f566644672282ffc",
               checkpoint:"8d8671a5e074874082c28383c4f6dce3666d9d95683386977cc0e3650c34a958"}
        if all(_digest(f)==h for f,h in proof.items()):
            before=json.loads(prior.read_text("utf8")); after=json.loads(latest.read_text("utf8"))
            if (after.get("meta") or {}).get("init_checkpoint_sha256")==proof[checkpoint]:
                entrants["dsh_01"]["verified_cumulative"]={
                    "steps":before["total_env_steps"]+after["total_env_steps"],
                    "seconds":round(before["wall_seconds"]+after["wall_seconds"],2),
                    "scope":"operator_verified_receipt_checkpoint_lineage",
                    "evidence":{f.relative_to(Path(root)).as_posix():h for f,h in proof.items()}}
    record = dict(tournament_id=HISTORICAL_RUN, event_id="S1", kind="historical_public_h2h",
                  roster=sorted(entrants), status="finished", leaderboard_sha256=HISTORICAL_BOARD,archive_sha256=archive_sha,archive_files=len(lines),
                  matches_sha256=_digest(p.parent/"matches.jsonl.gz"),
                  description="独立头对头公开地图；非三基准联赛或历史最终冠军榜")
    return board, entrants, record, HISTORICAL_KIT
