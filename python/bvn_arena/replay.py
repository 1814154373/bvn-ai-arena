"""Verify and expand archived replays (both full-frame and compact action-stream formats)."""
import gzip
import json
import math
from pathlib import Path
from typing import Any

from . import _bvn_core
from .budget import compute_ruleset_fingerprint
from .constants import DECISION_TIMEOUT_MS, NUM_ACTIONS, competition_rules
from .env import BvnDualEnv


def strip_replay_frames(replay: dict[str, Any]) -> dict[str, Any]:
    """Convert a full replay payload into a compact action-stream replay (50-100x smaller)."""
    compact = {k: v for k, v in replay.items() if k != "frames"}
    compact["format_version"] = "bvn_replay_compact_v1"
    return compact


def _reset_from_archive(env: BvnDualEnv, replay: dict, data_dir) -> None:
    rules = competition_rules(data_dir)
    qi = replay.get("initial_qi", [rules["initial_qi"]] * 2)
    if not isinstance(qi, list) or len(qi) != 2 or any(
        type(q) not in (float, int) or not 0 <= q <= rules["max_qi"] for q in qi
    ):
        raise ValueError("Invalid initial qi in replay")
    env.reset(replay["seed"], *qi)


def expand_replay(replay: dict[str, Any], data_dir=None, *, legal_counts=None) -> dict[str, Any]:
    """Deterministically reconstruct full per-frame snapshots from a compact replay."""
    if "frames" in replay and isinstance(replay["frames"], list) and replay["frames"]:
        return replay
    # Historic full frames remain viewable without re-simulation. Compact
    # streams are only meaningful under their exact original kernel/rules.
    if replay.get("kernel_sha256") != _bvn_core.KERNEL_SHA256:
        raise ValueError("Historical compact replay requires its original kernel")
    if replay.get("ruleset_fingerprint") != compute_ruleset_fingerprint(data_dir):
        raise ValueError("Historical compact replay requires its original ruleset")
    if replay.get("ruleset_id") != competition_rules(data_dir)["ruleset_id"]:
        raise ValueError("Historical compact replay requires its original ruleset_id")
    if type(replay.get("num_actions")) is not int or replay["num_actions"] != NUM_ACTIONS:
        raise ValueError("Historical compact replay requires its original action space")
    map_info = replay.get("map") or {}
    map_id = map_info.get("map_id") if isinstance(map_info, dict) else None
    env = BvnDualEnv(
        replay["p1"]["fighter_id"],
        replay["p2"]["fighter_id"],
        data_dir,
        replay["obs_delay_frames"],
        replay["mirror_p2"],
        True,
        replay["seed"],
        map_id=map_id,
    )
    _reset_from_archive(env, replay, data_dir)
    done = False
    for pair in replay["actions"]:
        if done or not isinstance(pair, list) or len(pair) != 2 or any(
            type(a) is not int or not 0 <= a < NUM_ACTIONS for a in pair
        ):
            raise ValueError("Invalid input sequence or input after terminal frame")
        if legal_counts is not None:
            for counts, mask in zip(legal_counts, env._core.current_action_masks()):
                for k, enabled in enumerate(mask):
                    counts[k] += enabled
        _, _, _, _, done, _ = env.step(*pair)
    rebuilt = json.loads(env.export_replay_json(replay["p1"]["bot_name"], replay["p2"]["bot_name"]))
    expanded = dict(replay)
    expanded["format_version"] = "bvn_replay_v1"
    expanded["frames"] = rebuilt["frames"]
    return expanded


def verify_replay(path: str | Path, data_dir=None) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        replay = json.load(stream)
    if replay.get("kernel_sha256") != _bvn_core.KERNEL_SHA256:
        raise ValueError("Kernel mismatch or historical replay without kernel identity")
    if replay.get("ruleset_fingerprint") != compute_ruleset_fingerprint(data_dir):
        raise ValueError("Replay ruleset fingerprint mismatch")
    if replay.get("ruleset_id") != competition_rules(data_dir)["ruleset_id"]:
        raise ValueError("Replay ruleset_id mismatch")
    if type(replay.get("num_actions")) is not int or replay["num_actions"] != NUM_ACTIONS:
        raise ValueError("Replay action space mismatch")
    actions = replay.get("actions")
    version = replay.get("format_version")
    is_compact = version == "bvn_replay_compact_v1"
    if (not isinstance(actions, list) or version not in ("bvn_replay_v1", "bvn_replay_compact_v1")
            or (is_compact and "frames" in replay)
            or (not is_compact and not isinstance(replay.get("frames"), list))):
        raise ValueError("Invalid replay format or payload")
    frames = None if is_compact else replay["frames"]
    if frames is not None and len(frames) != len(actions) + 1:
        raise ValueError("Frame and action counts differ")
    map_info = replay.get("map") or {}
    map_id = map_info.get("map_id") if isinstance(map_info, dict) else None
    env = BvnDualEnv(
        replay["p1"]["fighter_id"],
        replay["p2"]["fighter_id"],
        data_dir,
        replay["obs_delay_frames"],
        replay["mirror_p2"],
        True,
        replay["seed"],
        map_id=map_id,
    )
    _reset_from_archive(env, replay, data_dir)
    done = False
    last_damage_frame = 0
    watchdog = competition_rules(data_dir)["stall_watchdog_frames"]
    for index, pair in enumerate(actions):
        if index - last_damage_frame >= watchdog:
            raise ValueError("Input after no-damage watchdog")
        if done or not isinstance(pair, list) or len(pair) != 2 or any(type(a) is not int or not 0 <= a < NUM_ACTIONS for a in pair):
            raise ValueError("Invalid input sequence or input after terminal frame")
        _, _, _, _, done, info = env.step(*pair)
        if info["damage_dealt_p1"] or info["damage_dealt_p2"]:
            last_damage_frame = info["frame"]
    rebuilt = json.loads(env.export_replay_json(replay["p1"]["bot_name"], replay["p2"]["bot_name"]))
    for key in ("fps", "round_time_frames", "ruleset_id", "map"):
        if replay.get(key) != rebuilt.get(key):
            raise ValueError(f"Replay metadata differs from simulation: {key}")
    for key in ("p1", "p2"):
        if any(replay[key].get(k) != v for k, v in rebuilt[key].items()):
            raise ValueError("Fighter metadata differs from simulation")
    if frames is not None and frames != rebuilt["frames"]:
        raise ValueError("Archived frames differ from deterministic simulation")
    stats, verdict = replay["stats"], replay["adjudication"]
    reason, winner = verdict["reason"], verdict["winner"]
    p1_dq, p2_dq = verdict["p1_dq"], verdict["p2_dq"]
    if type(winner) is not int or type(p1_dq) is not bool or type(p2_dq) is not bool:
        raise ValueError("Invalid recorded verdict")
    if done:
        if p1_dq or p2_dq or (winner, reason) != (rebuilt["stats"]["winner"], rebuilt["stats"]["finish_reason"]):
            raise ValueError("Native game result differs from adjudication")
    elif p1_dq or p2_dq:
        r1, r2 = verdict["p1"]["reason"], verdict["p2"]["reason"]
        if p1_dq and p2_dq:
            expected = (0, f"double_dq({r1}; {r2})")
        elif p1_dq:
            expected = (2, f"p1_dq({r1})")
        else:
            expected = (1, f"p2_dq({r2})")
        if (winner, reason) != expected or bool(r1) != p1_dq or bool(r2) != p2_dq:
            raise ValueError("Invalid recorded forfeit")
    elif winner != 0 or reason not in {"technical_abort_no_damage", "technical_abort_operator"}:
        raise ValueError("Unfinished simulation requires a recorded technical abort or forfeit")
    elif reason == "technical_abort_no_damage":
        if len(actions) - last_damage_frame != watchdog:
            raise ValueError("Invalid recorded no-damage watchdog interval")
    if not done and len(actions) - last_damage_frame >= watchdog and reason != "technical_abort_no_damage":
        raise ValueError("Missing no-damage watchdog verdict")
    # These are consistency checks, not a reconstruction of historical process time.
    for side, dq in (("p1", p1_dq), ("p2", p2_dq)):
        evidence = verdict[side]
        calls, timeouts, illegal = (evidence.get(k) for k in ("decision_calls", "timeouts", "illegal_actions"))
        peak, cause = evidence.get("max_ms"), evidence.get("reason")
        if (any(type(n) is not int or n < 0 for n in (calls, timeouts, illegal))
                or not len(actions) <= calls <= len(actions) + int(p1_dq or p2_dq)
                or max(timeouts, illegal) > calls
                or type(peak) not in (int, float) or not math.isfinite(peak) or peak < 0
                or (not calls and peak != 0)
                or not isinstance(cause, str) or bool(cause) != dq
                or (not dq and (timeouts or illegal or peak > DECISION_TIMEOUT_MS))
                or (cause.startswith("illegal_action(") and not illegal)
                or (cause.startswith("act_hang_timeout(") and not timeouts)
                or (cause == f"act_hang_timeout(>{DECISION_TIMEOUT_MS:g}ms)" and peak <= DECISION_TIMEOUT_MS)):
            raise ValueError(f"Inconsistent recorded decision evidence for {side}")
        # An illegal return or a deadline miss terminates the match immediately.
        # No action from this final attempted frame enters the simulation.
        if (illegal > 1 or timeouts > 1
                or (timeouts and peak <= DECISION_TIMEOUT_MS and not cause.startswith("act_hang_timeout("))
                or (cause.startswith(("illegal_action(", "act_hang_timeout(")) and calls != len(actions) + 1)):
            raise ValueError(f"Impossible decision counts for {side}")
    if p1_dq != p2_dq:
        offender, other = ("p1", "p2") if p1_dq else ("p2", "p1")
        if (verdict[offender]["reason"].startswith(("illegal_action(", "act_hang_timeout("))
                and verdict[other]["decision_calls"] != len(actions) + 1):
            raise ValueError("Missing opponent decision on the forfeited frame")
    expected_stats = dict(rebuilt["stats"], winner=winner, finish_reason=reason)
    if stats != expected_stats:
        raise ValueError("Archived stats differ from adjudicated simulation")
    return {
        "seed": replay["seed"],
        "map_id": map_id or rebuilt["map"]["map_id"],
        "format": "compact" if is_compact else "full",
        "frames": len(actions),
        "winner": winner,
        "finish_reason": reason,
    }
