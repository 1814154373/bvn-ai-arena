"""Recheck a local two-policy pure-RL BO3 cup, including every recorded action.

This only reads archived outputs. Never import or invoke a bot named in an archive.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from bvn_arena.arena import MatchRecord, SeriesResult, _check_archived_series
from bvn_arena.constants import competition_rules
from bvn_arena.replay import verify_replay
from bvn_arena.scoring import rescore_tournament_payload


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory):
    raw = json.loads((directory / "leaderboard.json").read_text(encoding="utf-8"))
    require(raw["official"] is True and raw["isolated_processes"] is True
            and raw["track"] == "pure_rl" and raw["status"] == "finished"
            and raw["obs_delay_frames"] == 15, "Wrong cup settings")
    keys = ("bot", "rank", "score_rate", "bt_elo", "wins", "losses", "unresolved_series",
            "round_wins", "round_losses", "unresolved_rounds")
    rows = [{k: row[k] for k in keys} for row in raw["leaderboard"]]
    rescored = rescore_tournament_payload(raw)
    require(len(rows) == 2 and rows == [{k: row[k] for k in keys} for row in rescored["leaderboard"]],
            "Rescored results differ")
    groups = defaultdict(list)
    for match in raw["matches"]:
        groups[match["series_id"]].append(MatchRecord(**match))
    fixtures = set()
    digest = hashlib.sha256()
    frames = timeouts = illegal = verified = 0
    reasons = Counter()
    peak = 0.0
    rules = competition_rules()
    for data in raw["series"]:
        item = SeriesResult(**data)
        fixture = (item.p1_bot, item.p2_bot, item.p1_fighter, item.p2_fighter, item.map_id, item.seed)
        require(fixture not in fixtures, "Duplicate fixture")
        fixtures.add(fixture)
        rounds = sorted(groups.pop(item.series_id), key=lambda r: r.round_number)
        _check_archived_series(item, rounds, directory, rules, raw["replay_mode"])
        for rec in rounds:
            path = directory / rec.replay_path
            result = verify_replay(path)
            require((result["winner"], result["finish_reason"], result["frames"]) ==
                    (rec.winner, rec.finish_reason, rec.total_frames), "Replay mismatch")
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                replay = json.load(stream)
            digest.update(json.dumps(replay["actions"], separators=(",", ":")).encode() + b"\n")
            for seat in ("p1", "p2"):
                evidence = replay["adjudication"][seat]
                timeouts += evidence["timeouts"]
                illegal += evidence["illegal_actions"]
                peak = max(peak, evidence["max_ms"])
            frames += rec.total_frames
            reasons[rec.finish_reason] += 1
            verified += 1
    require(not groups and verified == raw["total_matches"], "Missing or orphan rounds")
    require(len(fixtures) == raw["total_series"] ==
            len(raw["fighters"])**2 * len(raw["maps"]) * raw["seeds_per_pair"] * 2,
            "Incomplete schedule")
    for a, b, f, g, mid, seed in fixtures:
        require((b, a, g, f, mid, seed) in fixtures, "Missing swapped fixture")
    return dict(rows=rows, series=len(fixtures), verified_rounds=verified,
                frames=frames, reasons=dict(reasons), timeouts=timeouts, illegal=illegal,
                max_ms=peak, actions_sha256=digest.hexdigest(), kernel=raw["kernel_sha256"],
                rules=raw["ruleset_fingerprint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), ensure_ascii=False, indent=2))
