"""Read-only tournament views. Keep the archived rating and adjudication untouched."""
from collections import Counter, defaultdict

from .constants import PUBLIC_MAPS, HIDDEN_MAPS, NUM_ACTIONS, ROSTER


def matchup_bucket(row):
    a, b = row.get("p1_fighter"), row.get("p2_fighter")
    if a in ROSTER and b in ROSTER:
        return a if a == b else "mixed"
    return "unknown"


def review(board):
    """Series are the scoring unit. A double KO in one round need not void the BO3."""
    series = board.get("series") or []
    if not series:
        return {}
    # Older summaries only stored a winner index. Never assign that result
    # to a bot by leaderboard order or present partial series as full coverage.
    names = [r["bot"] for r in board.get("leaderboard", []) if r.get("bot")]
    roster = set(names)
    if not roster or any(not isinstance(s, dict) or
                         s.get("p1_bot") not in roster or s.get("p2_bot") not in roster
                         for s in series):
        return {}
    by_player = {b: defaultdict(Counter) for b in names}
    pairs, rounds, causes = {}, Counter(), Counter()
    matchups = defaultdict(Counter)
    incident, samples = {}, {}
    clashes, stalled = set(), set()
    examples = {}
    for m in board.get("matches", []):
        reason = m.get("finish_reason")
        rounds[reason or "unknown"] += 1
        group = matchups[matchup_bucket(m)]
        group["rounds"] += 1
        group["double_ko"] += reason == "double_ko"
        if reason in ("double_ko", "technical_abort_no_damage"):
            if m.get("series_id") is not None:
                (clashes if reason == "double_ko" else stalled).add(m["series_id"])
        if m.get("replay_path") and m.get("match_index") is not None:
            if reason in ("double_ko", "technical_abort_no_damage"):
                examples.setdefault(reason, m)
                if m.get("series_id") is not None:
                    incident.setdefault((m["series_id"], reason), m["match_index"])
            if reason == "ko" and m.get("total_frames"):
                if "fastest" not in examples or m["total_frames"] < examples["fastest"]["total_frames"]:
                    examples["fastest"] = m
                hp = m.get(f"p{m.get('winner')}_hp")
                if hp and ("closest" not in examples or hp < examples["closest"]["hp"]):
                    examples["closest"] = dict(m, hp=hp)
        for side in ("p1", "p2"):
            bot = m.get(side + "_bot")
            if bot not in by_player:
                continue
            stats = by_player[bot]["rounds"]
            stats["games"] += 1
            stats["frames"] += m.get("total_frames", 0)
            for metric in ("damage_dealt", "hits_landed", "blocks", "escapes", "ghost_steps", "counters"):
                stats[metric] += m.get(f"{side}_{metric}", 0)

    maps = set()
    for s in series:
        a, b = s["p1_bot"], s["p2_bot"]
        sid, winner = s.get("series_id"), s.get("winner")
        mid = s.get("map_id")
        if mid:
            maps.add(mid)
        bucket = "public" if mid in PUBLIC_MAPS else "held_out" if mid in HIDDEN_MAPS else "unknown"
        first, second = sorted((a, b))
        pair = pairs.setdefault((first, second), Counter())
        matchup = matchup_bucket(s)
        group = matchups[matchup]
        group["series"] += 1
        if winner in (1, 2):
            pair["a" if (a if winner == 1 else b) == first else "b"] += 1
        else:
            if s.get("finish_reason") == "technical_abort_no_damage" or sid in stalled:
                key = "stall"
            elif sid in clashes and s.get("rounds") == 3:
                key = "double_ko_limit"
            else:
                key = "other"
            causes[key] += 1
            pair[key] += 1
            group["unresolved"] += 1
            group[key] += 1
            if key in ("stall", "double_ko_limit"):
                reason = "technical_abort_no_damage" if key == "stall" else "double_ko"
                if (sid, reason) in incident:
                    samples.setdefault(matchup, incident[sid, reason])
        for i, bot in enumerate((a, b), 1):
            groups = by_player[bot]
            result = "win" if i == winner else "loss" if winner in (1, 2) else "unresolved"
            for label in ("all", bucket, "map/"+str(mid), "p"+str(i), "fighter/"+str(s.get(f"p{i}_fighter"))):
                groups[label][result] += 1
                groups[label]["n"] += 1
            if result == "win" and s.get("score") in ([2, 0], [0, 2]):
                groups["all"]["sweeps"] += 1

    players = []
    for bot, groups in by_player.items():
        total = groups["all"]
        if not total["n"]:
            continue
        # Per-map omission is a sensitivity check, not a confidence interval.
        cuts = []
        if not groups["map/None"]["n"]:
            for mid in sorted(maps):
                omitted = groups["map/"+mid]
                n = total["n"] - omitted["n"]
                if n and omitted["n"]:
                    cuts.append(round(100*(total["win"] - omitted["win"])/n, 2))
        players.append(dict(bot=bot, scores={k:v for k,v in groups.items() if not k.startswith("map/")},
                            omission=[min(cuts),max(cuts)] if cuts else []))
    return dict(players=players, series=len(series), causes=dict(causes), rounds=dict(rounds),
                matchups=[dict(group=f, sample=samples.get(f), **matchups[f])
                          for f in (*ROSTER, "mixed", "unknown") if f in matchups],
                pairs=[dict(left=a, right=b, **v) for (a,b),v in pairs.items()],
                examples={k:{f:m.get(f) for f in ("match_index","series_id","round_number","total_frames","hp")}
                          for k,m in examples.items()})


def input_summary(matches, read_archive):
    """Count verified requests without simulating millions of frames on the UI path."""
    rows = defaultdict(Counter)
    games = 0
    for m in matches:
        if not m.get("replay_path") or not m.get("replay_sha256"):
            continue
        record = read_archive(m)
        actions = record["actions"]
        if len(actions) != m["total_frames"]:
            raise ValueError("录像帧数与比赛记录不符")
        for i in (1, 2):
            name = m[f"p{i}_bot"]
            # The board has the unambiguous label even for two identically named submissions.
            if record[f"p{i}"]["fighter_id"] != m[f"p{i}_fighter"]:
                raise ValueError("录像角色与比赛记录不符")
            counts = Counter(pair[i-1] for pair in actions)
            if any(type(a) is not int or not 0 <= a < NUM_ACTIONS for a in counts):
                raise ValueError("无效录像输入")
            row = rows[name]
            row["frames"] += len(actions)
            row["guard"] += counts[5]
            row["jump"] += counts[3]
            row["blocks"] += m.get(f"p{i}_blocks", 0)
        games += 1
    return dict(games=games, skipped=len(matches)-games, rows=[dict(bot=b, **v) for b,v in rows.items()])
