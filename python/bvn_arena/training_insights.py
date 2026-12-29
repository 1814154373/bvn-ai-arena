"""Data-only summaries shared by the organizer and the sandbox kit."""
from collections import Counter
import json
from pathlib import Path

FIGHTERS = ("ichigo", "naruto", "sasuke", "uryuu")


def number(value):
    if type(value) not in (float, int) or not 0 <= value <= 1e15:
        raise ValueError("invalid count")
    return value


def training(row):
    try:
        groups = {name: {} for name in ("fighters", "pairs", "maps", "opponents")}
        for key, v in row.get("breakdown", {}).items():
            us, them, mid, opponent = key.split("/", 3)
            if us not in FIGHTERS or them not in FIGHTERS or len(key) > 200:
                continue
            raw = {k: number(v.get(k, 0)) for k in ("games", "wins", "losses", "unresolved", "damage", "received")}
            if raw["wins"] + raw["losses"] + raw["unresolved"] != raw["games"]:
                continue
            for group, label in zip(groups.values(), (us, us+"/"+them, mid, opponent)):
                if len(group) >= 64 and label not in group:
                    continue
                item = group.setdefault(label, Counter())
                item.update(raw)
                if "max_gap" in v and "stalls" in v:
                    item["max_gap"] = max(item["max_gap"], number(v["max_gap"]))
                    item["stalls"] += number(v["stalls"])
                if opponent.split(":", 1)[0] in ("self", "snap", "current"):
                    item.update(self_games=raw["games"], self_wins=raw["wins"])
        if not groups["fighters"]:
            return {}
        for group in groups.values():
            for v in group.values():
                if v["games"]:
                    v["rate"] = round(100*v["wins"]/v["games"], 2)
                    v["net"] = round((v["damage"]-v["received"])/v["games"], 1)
        for name, v in groups["fighters"].items():
            a = row.get("decision_actions", {}).get(name, [])
            if isinstance(a, list) and len(a) == 21 and sum(map(number, a)):
                v.update(decisions=sum(a), top=a.index(max(a)), share=round(100*max(a)/sum(a), 1))
        rates = {k:v["rate"] for k,v in groups["fighters"].items() if "rate" in v}
        if len(rates) == 4:
            groups.update(macro=round(sum(rates.values())/4, 2),
                          weakest=[k for k,r in rates.items() if r == min(rates.values())],
                          gap=round(max(rates.values())-min(rates.values()), 2))
        return groups
    except (TypeError, AttributeError, ValueError, OverflowError):
        return {}


def evaluation(report):
    if report.get("diagnostics") is not True:
        return {}
    runs = report.get("comparisons", [report])
    if not isinstance(runs, list) or not 1 <= len(runs) <= 2:
        return {}
    rows = []
    for run in runs:
        if run.get("sha256") != report.get("sha256"):
            return {}
        rows.extend(evaluation_rows(run))
    return dict(sha256=str(report.get("sha256") or "")[:64], complete=report.get("complete", True) is True,
                mirror=report.get("mirror_only") is True, rows=rows)


def evaluation_rows(report):
    rows = []
    mode = {True: "argmax", False: "sample", None: "manifest"}.get(report.get("deterministic"), "manifest")
    for opponent, result in report["opponents"].items():
        for f in FIGHTERS:
            v = Counter()
            for series in result["series_rows"]:
                if series["us"] != f:
                    continue
                v["series"] += 1
                v["wins"] += series["outcome"] == "win"
                v["unresolved"] += series["outcome"] == "unresolved"
                v["losses"] += series["outcome"] == "loss"
                for g in series["games"]:
                    v["games"] += 1
                    v["double_ko"] += g["reason"] == "double_ko"
                    v["stalls"] += g["reason"] == "technical_abort_no_damage"
                    v["clashes"] += number(g["clashes"])
                    for field in ("repeat", "no_damage"):
                        v[field] = max(v[field], number(g[field]))
            if v["games"]:
                rows.append(dict(fighter=f, mode=mode, opponent=opponent[:160], **v))
        if len(rows) > 128:
            raise ValueError("too many diagnostic rows")
    return rows


def main():
    results = Path("results")
    latest = sorted(results.glob("*/latest.json"), key=lambda p:p.stat().st_mtime)
    if latest:
        path = latest[-1]
        row = json.loads(path.read_text("utf8"))
        print(path, "steps", row.get("total_env_steps"), "sps", row.get("sps"))
        print(json.dumps(training(row), ensure_ascii=False))
    else:
        print("No latest.json in results/<run>/ yet")
    report = results/"diagnostics.json"
    if report.is_file():
        print(json.dumps(evaluation(json.loads(report.read_text("utf8"))), ensure_ascii=False))


if __name__ == "__main__":
    main()
