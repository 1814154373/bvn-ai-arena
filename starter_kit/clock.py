"""Read-only competition clock for timed multi-model BVN AI Arena runs.

Usage:
    python starter_kit/clock.py
    python starter_kit/clock.py --init --minutes 45 --min-stop 0 --stage "BVN Strong RL"
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

DEFAULT_CLOCK = Path("clock.json")


def _hm(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


def _mins(sec: float) -> str:
    return f"{sec / 60.0:.1f}"


def format_clock_message(d: dict, now: float) -> str:
    stage = str(d.get("stage", "本阶段比赛"))
    start = float(d["start"])
    deadline = float(d["deadline"])
    used = max(0.0, now - start)
    total = max(0.0, deadline - start)
    submit = str(d.get("submit", "submissions/<代号>/"))
    lines = [f"{stage}：{_hm(start)} 开始，{_hm(deadline)} 截止，共 {_mins(total)} 分钟。"]
    if now < deadline:
        lines.append(f"已用 {_mins(used)} 分钟，还剩 {_mins(deadline - now)} 分钟。")
        if d.get("earliest") is not None:
            earliest = float(d["earliest"])
            if now < earliest:
                lines.append(
                    f"开赛未满 {_mins(earliest - start)} 分钟不能提前交卷："
                    f"{_hm(earliest)} 以后方可收尾（还差 {_mins(earliest - now)} 分钟）。"
                )
            else:
                lines.append(
                    f"已过最早交卷时刻 {_hm(earliest)}。时间未到建议继续迭代验证，提前交卷无额外加分。"
                )
        lines.append(f"截止时刻以 `{submit}` 内的最终文件为准。")
    else:
        lines.append(f"时间已到（已用 {_mins(used)} 分钟）。请立即冻结 `{submit}` 并完成最终验收。")
    return "\n".join(lines)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    p = argparse.ArgumentParser(description="BVN AI Arena read-only competition clock")
    p.add_argument("--file", type=Path, default=DEFAULT_CLOCK)
    p.add_argument("--init", action="store_true", help="Host-only: write a new clock.json")
    p.add_argument("--minutes", type=float, default=45.0)
    p.add_argument("--min-stop", type=float, default=0.0)
    p.add_argument("--stage", type=str, default="BVN AI Arena 正式赛")
    p.add_argument("--submit", type=str, default="submissions/<bot_name>/")
    args = p.parse_args()

    if "BVN_DEADLINE" in os.environ:
        print(format_clock_message(dict(start=os.environ["BVN_START"],
            deadline=os.environ["BVN_DEADLINE"], submit="submissions/" + os.environ["BVN_SEAT"]), time.time()))
        return

    if args.init:
        now = time.time()
        payload = {
            "stage": args.stage,
            "start": now,
            "deadline": now + args.minutes * 60.0,
            "earliest": now + args.min_stop * 60.0 if args.min_stop > 0 else None,
            "submit": args.submit,
        }
        args.file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Initialized {args.file}:")
        print(format_clock_message(payload, now))
        return

    try:
        data = json.loads(args.file.read_text(encoding="utf-8-sig"))
        print(format_clock_message(data, time.time()))
    except (OSError, ValueError, KeyError, TypeError):
        print(
            f"未找到计时文件 `{args.file}`。正式赛由主办方在开赛时生成；"
            "若处于非限时练习模式，请自行按任务书节点把控训练与评测节奏。"
        )


if __name__ == "__main__":
    main()
