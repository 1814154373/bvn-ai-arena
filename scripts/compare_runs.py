"""Compare frozen training receipts and match evidence without loading entrant code."""
import argparse
import hashlib
import json
from pathlib import Path


def compare(base, output, parents=()):
    board = json.loads((base/"_matches/leaderboard.json").read_text("utf8"))
    previous = {hashlib.sha256((d/"policy.pt").read_bytes()).hexdigest(): d for d in parents}
    report = {"maps": board["maps"], "series": board["total_series"], "entrants": {}}
    lines = ["# 训练与实战对照", "", f"共 {board['total_series']} 场 BO3，地图 " + "、".join(board["maps"]),
             "", "积分率分母含未决。训练量来自选手收据，累计只统计可追溯的训练链，缺失时显示 —。动作分布为训练数据。", "",
             "|席位|Elo|末段步数|累计步数|累计秒|积分率|胜 / 负 / 未决|场均净伤害|最高连击|P99 ms|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    for row in board["leaderboard"]:
        name = row["bot"]
        folder = base/name
        if folder.resolve().parent != base.resolve():
            raise ValueError("Invalid entrant")
        builtin = name in {"COM_Hell", "COM_VeryHard"}
        receipt = {} if builtin else json.loads((folder/"training_receipt.json").read_text("utf8"))
        meta = receipt.get("meta", {})
        steps = meta.get("cumulative_env_steps")
        wall = meta.get("cumulative_wall_seconds")
        parent = previous.get(meta.get("init_checkpoint_sha256"))
        if steps is None and parent:
            prior = json.loads((parent/"training_receipt.json").read_text("utf8"))
            if prior["bot_name"] != name or prior["kernel_sha256"] != receipt["kernel_sha256"]:
                raise ValueError("Invalid parent receipt")
            steps = prior["total_env_steps"] + receipt["total_env_steps"]
            wall = prior["wall_seconds"] + receipt["wall_seconds"]
        wall_text = f"{wall:.2f}" if isinstance(wall, (float, int)) else "—"
        last = "—" if builtin else f"{receipt['total_env_steps']:,}"
        rating = row.get("elo") if board.get("rating_system") == "elo" else None
        lines.append(f"|{name}|{rating if rating is not None else '—'}|{last}|{steps or '—'}|{wall_text}|{row['score_rate']}%|"
                     f"{row['wins']} / {row['losses']} / {row['unresolved_series']}|{row['net_hp_diff']}|"
                     f"{row['best_combo']}|{row['p99_latency_ms']}|")
        split = {}
        for game in board["series"]:
            side = 1 if game["p1_bot"] == name else 2
            if game[f"p{side}_bot"] != name:
                continue
            for key in (f"首局 P{side}", game["map_id"], game[f"p{side}_fighter"],
                        "对手 " + game[f"p{3-side}_bot"]):
                counts = split.setdefault(key, [0, 0, 0])
                counts[0 if game["winner"] == side else 1 if game["winner"] == 3-side else 2] += 1
        report["entrants"][name] = dict(training=receipt, results=row, cumulative_steps=steps, cumulative_seconds=wall,
                                        tactics=board["tactical_profiles"].get(name), splits=split)
        details.extend(["", f"## {name}", "", str(meta.get("algorithm", "未说明")).replace("\n", " "),
                        "", "内置基准" if builtin else f"末段 {receipt['wall_seconds']} 秒，{receipt['num_envs']} 环境，种子 {receipt['seed']}。",
                        "", "|BO3 分组|胜|负|未胜负|积分率|", "|---|---:|---:|---:|---:|"])
        for key, (wins, losses, other) in split.items():
            details.append(f"|{key}|{wins}|{losses}|{other}|{wins/(wins+losses+other):.1%}|")
        for change in meta.get("changes", []):
            step = change.get("steps", change.get("step", "—"))
            details.append(f"\n- 第 {step} 步调整 " + json.dumps(change["plan"], ensure_ascii=False))
        for fighter, counts in meta.get("decision_actions", {}).items():
            if sum(counts):
                top = sorted(range(len(counts)), key=counts.__getitem__, reverse=True)[:3]
                details.append(f"\n- {fighter} 可选动作帧 {sum(counts)}，常用动作 " +
                               "、".join(f"ID {i} ({counts[i]/sum(counts):.1%})" for i in top))
    output.mkdir(parents=True, exist_ok=True)
    (output/"comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    (output/"comparison.md").write_text("\n".join(lines+details)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cup", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parent", type=Path, action="append", default=[])
    args = parser.parse_args()
    compare(args.cup, args.out or args.cup, args.parent)
