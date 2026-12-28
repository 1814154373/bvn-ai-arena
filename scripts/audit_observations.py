"""Validate the frozen numeric archive and report observed values, without running any game."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit/native3886-20261227"


def check(entry, data):
    if len(data) != entry.get("size", entry.get("bytes")) or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Size or digest mismatch for {entry['path']}")


def changes(samples, side, key):
    return " ".join(f"{s['f']}={s[side][key]}" for i, s in enumerate(samples)
                    if i == 0 or s[side][key] != samples[i-1][side][key])


def summarize(name, case):
    samples = case["samples"]
    row = dict(case=name, gap=case["prep"].get("gap"), first=samples[0]["f"], last=samples[-1]["f"])
    for side in ("p1", "p2"):
        for key in ("st", "mcL", "allowHit", "hp", "qi", "sp"):
            row[f"{side}_{key}"] = changes(samples, side, key)
        for key in ("x", "y"):
            row[f"{side}_{key}"] = " ".join(f"{s['f']}={s[side][key]}" for s in samples)
    row["loss_events"] = " ".join(f"{e['f']}={e['who']}" for e in case["events"] if e["evType"] == "LOSE_HP")
    return row


# Only numeric trials with known input intent. Chain HP deltas are bounded by
# the next attack label, and never attributed to each individual strike twice.
LABELS = {
    "attack_1": "砍1", "attack_2": "砍2", "attack_3": "砍3", "z_attack_4": "砍4",
    "air_attack": "跳砍", "skill_down": "砍技1", "skill_up": "砍技2", "ranged": "招1",
    "air_ranged": "跳招", "skill_special_down": "招2", "skill_special_up": "招3",
    "counter_chidori": "招22", "throw": "摔1", "throw_skill": "摔2", "bisha": "必杀",
    "air_bisha": "空中必杀", "bisha_up": "上必杀", "bisha_super": "超必杀",
}


def move_table(cases):
    lines = [
        "# 3.8.8.6 招式采样索引",
        "",
        "运行 `python scripts/audit_observations.py --moves <新文件.md>` 生成。按当前四份角色配置逐项列出，包括禁用占位项。"
        "同招式优先选有对应动作标签、出现扣血、窗口较长的非防御样本。另用全量 CSV 核对其他距离与防御。",
        "",
        "发动帧取 P1 首次出现对应标签的采样帧。扣血列为该帧起 P2 的逐次血量下降，连段在下一招标签前截断。"
        "有扣血只说明这个窗口内发生伤害。未见标签、未扣血或窗口结束时动作仍在继续，都不能推出原版不存在该招或最终伤害为零。",
        "",
        "|角色|配置项|样本|发动帧|窗口末帧|扣血帧与数值|末帧动作标签|",
        "|---|---|---|---:|---:|---|---|",
    ]
    for fighter in ("ichigo", "naruto", "sasuke", "uryuu"):
        config = json.loads((ROOT / f"data/fighters/{fighter}.json").read_text(encoding="utf-8"))
        for move in config["moves"]:
            chain = move in {"attack_2", "attack_3", "z_attack_4"}
            suffix = "attack_chain" if chain else "bisha_close" if move == "bisha" else move
            prefixes = [fighter + "_"]
            if fighter == "naruto":
                prefixes.append("full_n_")
            candidates = []
            for name, case in cases.items():
                if case["ready"]["p1"] != fighter or "guard" in name:
                    continue
                if move == "counter_chidori":
                    if name != "counter_auto":
                        continue
                elif not any(name == prefix + suffix or name.startswith(prefix + suffix + "_")
                             for prefix in prefixes):
                    continue
                samples = case["samples"]
                start = next((i for i, s in enumerate(samples) if s["p1"]["mcL"] == LABELS[move]), None)
                end = len(samples)
                if chain and start is not None:
                    end = next((i for i in range(start + 1, end)
                                if samples[i]["p1"]["mcL"] in {"砍2", "砍3", "砍4"}
                                and samples[i]["p1"]["mcL"] != LABELS[move]), end)
                losses = []
                if start is not None:
                    for i in range(max(1, start), end):
                        delta = samples[i-1]["p2"]["hp"] - samples[i]["p2"]["hp"]
                        if delta > 0:
                            losses.append(f"{samples[i]['f']}→{delta:g}")
                last = samples[end-1]
                rank = (start is not None, bool(losses), last["f"], name)
                candidates.append((rank, name, samples[start]["f"] if start is not None else "未见",
                                   last["f"], "、".join(losses) or "未见", last["p1"]["mcL"]))
            _, name, first, last, losses, label = max(candidates)
            lines.append(f"|{fighter}|`{move}`|{name}|{first}|{last}|{losses}|{label}|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--moves", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Original unmodified checkpoint directory")
    args = parser.parse_args()
    manifest = json.loads((AUDIT / "manifest.json").read_text(encoding="utf-8"))
    if args.checkpoint:
        for item in manifest["source_files"]:
            check(item, (args.checkpoint / item["path"]).read_bytes())
    archive = manifest["archive"]
    path = ROOT / archive["path"]
    check(archive, path.read_bytes())
    rows = []
    cases = {}
    with ZipFile(path) as z:
        names = [m["path"] for m in archive["members"]]
        if len(names) != len(set(names)) or sorted(names) != sorted(z.namelist()):
            raise ValueError("Unexpected, missing or duplicate archive entry")
        for item in archive["members"]:
            name = item["path"]
            data = z.read(name)
            check(item, data)
            if name.endswith(".json.gz"):
                key = name[6:-8]
                case = json.loads(gzip.decompress(data))
                rows.append(summarize(key, case))
                if args.moves:
                    cases[key] = case
    if len(rows) != archive["per_case_count"]:
        raise ValueError("Observation count mismatch")
    if args.moves:
        with args.moves.open("x", encoding="utf-8") as output:
            output.write(move_table(cases))
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(names)} members, parsed {len(rows)} observations, SHA256 {archive['sha256']}")


if __name__ == "__main__":
    main()
