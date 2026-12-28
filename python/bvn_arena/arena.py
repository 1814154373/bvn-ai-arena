from __future__ import annotations

from array import array
import atexit
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from itertools import combinations, product

import numpy as np

from .bot_api import (
    FighterBot,
    OnnxPolicyBot,
    SandboxedBotWrapper,
    SubprocessBotRunner,
    load_bot_from_spec,
    submission_identity,
)
from . import _bvn_core
from .budget import compute_file_sha256, compute_ruleset_fingerprint, verify_training_receipt
from .constants import (
    DECISION_TIMEOUT_MS,
    DEFAULT_MAP_ID,
    DEFAULT_OBS_DELAY_FRAMES,
    NUM_ACTIONS,
    ROSTER,
    RULES,
    competition_rules,
    default_data_dir,
    resolve_map_pool,
)
from .env import BvnDualEnv
from .replay import strip_replay_frames
from .scoring import (
    rank_leaderboard, rank_final_elo, STRONG,
    compute_4x4_fighter_matrix,
    compute_bt_with_ci,
    compute_tactical_profiles,
)


@dataclass
class MatchRecord:
    p1_bot: str
    p2_bot: str
    p1_fighter: str
    p2_fighter: str
    seed: int
    winner: int  # 0 draw, 1 p1, 2 p2
    finish_reason: str
    total_frames: int
    p1_hp: float
    p2_hp: float
    p1_hp_rem_pct: float
    p2_hp_rem_pct: float
    p1_hp_lost: float
    p2_hp_lost: float
    p1_ko_kill: bool
    p2_ko_kill: bool
    p1_damage_dealt: float
    p2_damage_dealt: float
    p1_hits_landed: int
    p2_hits_landed: int
    p1_max_combo: int
    p2_max_combo: int
    p1_blocks: int
    p2_blocks: int
    p1_ghost_steps: int
    p2_ghost_steps: int
    p1_escapes: int
    p2_escapes: int
    p1_counters: int
    p2_counters: int
    p1_guard_breaks: int
    p2_guard_breaks: int
    p1_avg_ms: float
    p2_avg_ms: float
    p1_p99_ms: float
    p2_p99_ms: float
    p1_max_ms: float
    p2_max_ms: float
    p1_timeouts: int
    p2_timeouts: int
    p1_illegal_actions: int
    p2_illegal_actions: int
    p1_dq: bool
    p2_dq: bool
    p1_bot_spec: str | None = None
    p2_bot_spec: str | None = None
    replay_path: str | None = None
    series_id: int | None = None
    round_number: int | None = None
    replay_sha256: str | None = None
    map_id: str = DEFAULT_MAP_ID
    p1_qi_start: float = 0.0
    p2_qi_start: float = 0.0
    p1_qi_end: float = 0.0
    p2_qi_end: float = 0.0


@dataclass
class SeriesResult:
    series_id: int
    p1_bot: str
    p2_bot: str
    seed: int
    score: list[int]
    winner: int
    finish_reason: str
    rounds: int
    map_id: str = DEFAULT_MAP_ID
    p1_fighter: str = ""
    p2_fighter: str = ""
    run_batch: int = 1


def _fighter_max_hp_map(data_dir: str | Path | None) -> dict[str, float]:
    d = Path(data_dir) if data_dir else default_data_dir()
    out: dict[str, float] = {}
    multiplier = competition_rules(d)["hp_multiplier"]
    for fid in ROSTER:
        cfg = json.loads((d / "fighters" / f"{fid}.json").read_text(encoding="utf-8"))
        out[fid] = float(cfg["max_hp"]) * multiplier
    return out


def _ensure_unique_names(raw_names: list[str]) -> list[str]:
    """Collision-proof display name disambiguation (e.g. ['A', 'A', 'A#1'] -> ['A#2', 'A#3', 'A#1'])."""
    counts: dict[str, int] = {}
    for n in raw_names:
        counts[n] = counts.get(n, 0) + 1
    reserved_uniques = {n for n, c in counts.items() if c == 1}
    used: set[str] = set(reserved_uniques)
    counters: dict[str, int] = {}
    unique: list[str] = []
    for n in raw_names:
        if counts[n] == 1:
            unique.append(n)
        else:
            k = counters.get(n, 0) + 1
            while f"{n}#{k}" in used:
                k += 1
            counters[n] = k
            cand = f"{n}#{k}"
            used.add(cand)
            unique.append(cand)
    return unique


def _run_match_with_runners(
    w1: SandboxedBotWrapper | SubprocessBotRunner,
    w2: SandboxedBotWrapper | SubprocessBotRunner,
    p1_fighter: str,
    p2_fighter: str,
    seed: int,
    obs_delay_frames: int,
    record_replay: bool,
    replay_output_path: str | Path | None,
    data_dir: str | Path | None,
    max_hp_map: dict[str, float],
    p1_spec: str | None = None,
    p2_spec: str | None = None,
    progress: Callable[[dict], None] | None = None,
    abort: Callable[[], bool] | None = None,
    map_id: str | None = None,
    replay_mode: str = "full",
    initial_qi_p1: float | None = None,
    initial_qi_p2: float | None = None,
) -> MatchRecord:
    env = BvnDualEnv(
        p1_fighter=p1_fighter,
        p2_fighter=p2_fighter,
        data_dir=data_dir,
        obs_delay_frames=obs_delay_frames,
        mirror_p2=True,
        record_replay=record_replay or (replay_output_path is not None and replay_mode != "none"),
        seed=seed,
        map_id=map_id,
    )
    w1.reset_match_stats()
    w2.reset_match_stats()

    o1, o2 = env.reset(seed=seed, initial_qi_p1=initial_qi_p1, initial_qi_p2=initial_qi_p2)
    init_st = env.stats()
    p1_qi_start = float(init_st["p1_qi"])
    p2_qi_start = float(init_st["p2_qi"])
    w1.reset(p1_fighter, p2_fighter, side=0, seed=seed)
    w2.reset(p2_fighter, p1_fighter, side=1, seed=seed)

    done = False
    winner = 0
    reason = ""

    if w1.disqualified or w2.disqualified:
        done = True
        if w1.disqualified and w2.disqualified:
            winner = 0
            reason = f"double_dq({w1.disqualify_reason}; {w2.disqualify_reason})"
        elif w1.disqualified:
            winner = 2
            reason = f"p1_dq({w1.disqualify_reason})"
        else:
            winner = 1
            reason = f"p2_dq({w2.disqualify_reason})"

    last_damage_frame = 0
    watchdog = competition_rules(data_dir)["stall_watchdog_frames"]
    frame = 0
    while not done:
        if progress and frame % 60 == 0:
            progress({"frame": frame, "p1_bot": w1.name, "p2_bot": w2.name,
                      "p1_fighter": p1_fighter, "p2_fighter": p2_fighter,
                      "last_damage_frame": last_damage_frame, "seed": seed})
        if abort and abort():
            reason = "technical_abort_operator"
            break
        m1, m2 = env.action_masks()
        a1 = w1.act(o1, m1)
        a2 = w2.act(o2, m2)
        if w1.disqualified and w2.disqualified:
            winner = 0
            reason = f"double_dq({w1.disqualify_reason}; {w2.disqualify_reason})"
            break
        if w1.disqualified:
            winner = 2
            reason = f"p1_dq({w1.disqualify_reason})"
            break
        if w2.disqualified:
            winner = 1
            reason = f"p2_dq({w2.disqualify_reason})"
            break
        o1, o2, _, _, done, info = env.step(a1, a2)
        frame = info["frame"]
        if info["damage_dealt_p1"] or info["damage_dealt_p2"]:
            last_damage_frame = info["frame"]
        if not done and info["frame"] - last_damage_frame >= watchdog:
            reason = "technical_abort_no_damage"
            winner = 0
            break

    st = env.stats()
    if not reason:
        winner = int(st["winner"])
        reason = str(st["finish_reason"])

    saved_replay: str | None = None
    if replay_output_path is not None and replay_mode != "none":
        rp = Path(replay_output_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        replay = json.loads(env.export_replay_json(w1.name, w2.name))
        replay["stats"].update(winner=winner, finish_reason=reason)
        replay["kernel_sha256"] = _bvn_core.KERNEL_SHA256
        replay["ruleset_fingerprint"] = compute_ruleset_fingerprint(data_dir)
        replay["num_actions"] = NUM_ACTIONS
        replay["initial_qi"] = [p1_qi_start, p2_qi_start]
        replay["adjudication"] = {"winner": winner, "reason": reason,
                                  "p1_dq": w1.disqualified, "p2_dq": w2.disqualified}
        for key, spec, runner in (("p1", p1_spec, w1), ("p2", p2_spec, w2)):
            replay[key]["bot_spec"] = spec
            replay[key]["artifact_sha256"] = (runner.artifact_sha256 if isinstance(runner, SubprocessBotRunner)
                                               else submission_identity(spec))
            replay["adjudication"][key] = {"reason": runner.disqualify_reason,
                "decision_calls": runner.latency.calls, "timeouts": runner.latency.timeouts,
                "illegal_actions": runner.latency.illegal_actions, "max_ms": runner.latency.max_ms}
        if replay_mode == "compact":
            replay = strip_replay_frames(replay)
        if rp.suffix == ".gz":
            with gzip.open(rp, "wt", encoding="utf-8", compresslevel=1) as stream:
                json.dump(replay, stream, ensure_ascii=False, separators=(",", ":"))
        else:
            rp.write_text(json.dumps(replay, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        saved_replay = str(rp)

    p1_hp = float(st["p1_hp"])
    p2_hp = float(st["p2_hp"])
    p1_max = max_hp_map.get(p1_fighter, 1000.0)
    p2_max = max_hp_map.get(p2_fighter, 1000.0)
    p1_hp_lost = round(max(0.0, p1_max - p1_hp), 1)
    p2_hp_lost = round(max(0.0, p2_max - p2_hp), 1)
    p1_ko_kill = (winner == 1 and reason == "ko") or reason == "double_ko"
    p2_ko_kill = (winner == 2 and reason == "ko") or reason == "double_ko"

    return MatchRecord(
        p1_bot=w1.name,
        p2_bot=w2.name,
        p1_fighter=p1_fighter,
        p2_fighter=p2_fighter,
        seed=seed,
        winner=winner,
        finish_reason=reason,
        total_frames=int(st["total_frames"]),
        p1_hp=round(p1_hp, 1),
        p2_hp=round(p2_hp, 1),
        p1_hp_rem_pct=round(p1_hp / p1_max * 100.0, 2),
        p2_hp_rem_pct=round(p2_hp / p2_max * 100.0, 2),
        p1_hp_lost=p1_hp_lost,
        p2_hp_lost=p2_hp_lost,
        p1_ko_kill=p1_ko_kill,
        p2_ko_kill=p2_ko_kill,
        p1_damage_dealt=round(float(st["p1_damage_dealt"]), 1),
        p2_damage_dealt=round(float(st["p2_damage_dealt"]), 1),
        p1_hits_landed=int(st["p1_hits_landed"]),
        p2_hits_landed=int(st["p2_hits_landed"]),
        p1_max_combo=int(st["p1_max_combo"]),
        p2_max_combo=int(st["p2_max_combo"]),
        p1_blocks=int(st["p1_blocks"]),
        p2_blocks=int(st["p2_blocks"]),
        p1_ghost_steps=int(st["p1_ghost_steps"]),
        p2_ghost_steps=int(st["p2_ghost_steps"]),
        p1_escapes=int(st["p1_escapes"]),
        p2_escapes=int(st["p2_escapes"]),
        p1_counters=int(st["p1_counters"]),
        p2_counters=int(st["p2_counters"]),
        p1_guard_breaks=int(st["p1_guard_breaks"]),
        p2_guard_breaks=int(st["p2_guard_breaks"]),
        p1_avg_ms=w1.latency.avg_ms,
        p2_avg_ms=w2.latency.avg_ms,
        p1_p99_ms=w1.latency.p99_ms,
        p2_p99_ms=w2.latency.p99_ms,
        p1_max_ms=w1.latency.max_ms,
        p2_max_ms=w2.latency.max_ms,
        p1_timeouts=w1.latency.timeouts,
        p2_timeouts=w2.latency.timeouts,
        p1_illegal_actions=w1.latency.illegal_actions,
        p2_illegal_actions=w2.latency.illegal_actions,
        p1_dq=w1.disqualified,
        p2_dq=w2.disqualified,
        p1_bot_spec=p1_spec,
        p2_bot_spec=p2_spec,
        replay_path=saved_replay,
        replay_sha256=compute_file_sha256(saved_replay) if saved_replay else None,
        map_id=env.map_id,
        p1_qi_start=p1_qi_start,
        p2_qi_start=p2_qi_start,
        p1_qi_end=float(st["p1_qi"]),
        p2_qi_end=float(st["p2_qi"]),
    )


def play_match(
    p1_bot: FighterBot | str,
    p2_bot: FighterBot | str,
    p1_fighter: str = "ichigo",
    p2_fighter: str = "naruto",
    seed: int = 1,
    obs_delay_frames: int = DEFAULT_OBS_DELAY_FRAMES,
    timeout_ms: float = DECISION_TIMEOUT_MS,
    max_illegal_actions: int = 1,
    isolated: bool | None = None,
    required_track: str = "open",
    record_replay: bool = False,
    replay_output_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    spec_labels: dict[str, str] | None = None,
    map_id: str | None = None,
    replay_mode: str = "full",
    initial_qi_p1: float | None = None,
    initial_qi_p2: float | None = None,
) -> MatchRecord:
    """Run a single 1v1 match. When `isolated=True` and specs are strings, runs each bot in its own OS process."""
    max_hp_map = _fighter_max_hp_map(data_dir)
    labels = spec_labels or {}
    if isolated is None:
        isolated = isinstance(p1_bot, str) and isinstance(p2_bot, str)
    if required_track == "pure_rl":
        for entry in (p1_bot, p2_bot):
            if not isinstance(entry, str):
                raise ValueError("pure_rl requires an auditable submission path")
            verify_training_receipt(entry, expected_obs_delay=obs_delay_frames, data_dir=data_dir)
    if isolated and isinstance(p1_bot, str) and isinstance(p2_bot, str):
        with (
            SubprocessBotRunner(
                p1_bot,
                required_track=required_track,
                timeout_ms=timeout_ms,
                max_illegal_actions=max_illegal_actions,
            ) as w1,
            SubprocessBotRunner(
                p2_bot,
                required_track=required_track,
                timeout_ms=timeout_ms,
                max_illegal_actions=max_illegal_actions,
            ) as w2,
        ):
            names = _ensure_unique_names([w1.name, w2.name])
            w1._override_name = names[0]
            w2._override_name = names[1]
            return _run_match_with_runners(
                w1,
                w2,
                p1_fighter,
                p2_fighter,
                seed,
                obs_delay_frames,
                record_replay,
                replay_output_path,
                data_dir,
                max_hp_map,
                p1_spec=labels.get(p1_bot, p1_bot),
                p2_spec=labels.get(p2_bot, p2_bot),
                map_id=map_id,
                replay_mode=replay_mode,
                initial_qi_p1=initial_qi_p1,
                initial_qi_p2=initial_qi_p2,
            )

    b1 = load_bot_from_spec(p1_bot) if isinstance(p1_bot, str) else p1_bot
    b2 = load_bot_from_spec(p2_bot) if isinstance(p2_bot, str) else p2_bot
    if required_track == "pure_rl":
        for b in (b1, b2):
            if not isinstance(b, OnnxPolicyBot) or b.track != "pure_rl":
                raise ValueError(
                    f"pure_rl track requires OnnxPolicyBot, got {type(b).__name__} ({b.name})"
                )
    names = _ensure_unique_names([b1.name, b2.name])
    w1 = SandboxedBotWrapper(
        b1, timeout_ms=timeout_ms, max_illegal_actions=max_illegal_actions, display_name=names[0]
    )
    w2 = SandboxedBotWrapper(
        b2, timeout_ms=timeout_ms, max_illegal_actions=max_illegal_actions, display_name=names[1]
    )
    return _run_match_with_runners(
        w1,
        w2,
        p1_fighter,
        p2_fighter,
        seed,
        obs_delay_frames,
        record_replay,
        replay_output_path,
        data_dir,
        max_hp_map,
        p1_spec=labels.get(p1_bot, p1_bot) if isinstance(p1_bot, str) else None,
        p2_spec=labels.get(p2_bot, p2_bot) if isinstance(p2_bot, str) else None,
        map_id=map_id,
        replay_mode=replay_mode,
        initial_qi_p1=initial_qi_p1,
        initial_qi_p2=initial_qi_p2,
    )


def compute_bradley_terry_elo(
    bot_names: Sequence[str],
    records: Sequence[MatchRecord | SeriesResult],
    prior_strength: float = 0.25,
    iterations: int = 250,
) -> dict[str, float]:
    """Order-invariant Bradley-Terry MLE Elo rating (permutation-invariant across match order)."""
    m = len(bot_names)
    if m == 0:
        return {}
    idx = {name: i for i, name in enumerate(bot_names)}
    wins = [[0.0] * m for _ in range(m)]
    games = [[0] * m for _ in range(m)]

    for r in records:
        if r.winner not in (1, 2) and (isinstance(r, SeriesResult) or r.finish_reason != "double_ko"):
            continue
        if r.p1_bot not in idx or r.p2_bot not in idx:
            continue
        i, j = idx[r.p1_bot], idx[r.p2_bot]
        if i == j:
            continue
        games[i][j] += 1
        games[j][i] += 1
        if r.winner == 1:
            wins[i][j] += 1.0
        elif r.winner == 2:
            wins[j][i] += 1.0
        else:
            wins[i][j] += 0.5
            wins[j][i] += 0.5

    strength = [1.0] * m
    for _ in range(iterations):
        nxt = [1.0] * m
        for i in range(m):
            w_i = prior_strength + sum(wins[i][j] for j in range(m) if j != i)
            denom = (2.0 * prior_strength) / (strength[i] + 1.0)
            for j in range(m):
                if i != j and games[i][j] > 0:
                    denom += games[i][j] / (strength[i] + strength[j])
            nxt[i] = w_i / max(denom, 1e-12)
        mean_log = sum(math.log(max(x, 1e-12)) for x in nxt) / m
        scale = math.exp(mean_log)
        strength = [x / scale for x in nxt]

    return {
        name: round(1500.0 + 400.0 * math.log10(max(strength[i], 1e-12)), 1)
        for i, name in enumerate(bot_names)
    }


def _read_training_receipt(spec: str | None) -> dict[str, Any]:
    if not spec or spec.startswith("builtin:"):
        return {}
    p = Path(spec)
    receipt = (p / "training_receipt.json") if p.is_dir() else (p.parent / "training_receipt.json")
    if receipt.is_file():
        try:
            return json.loads(receipt.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


_WORKER_CTX: dict[str, Any] = {}


def _worker_cleanup() -> None:
    for r in _WORKER_CTX.get("runners", {}).values():
        try:
            r.close()
        except Exception:
            pass
    _WORKER_CTX.clear()


def _worker_init(config: dict[str, Any]) -> None:
    _worker_cleanup()
    atexit.register(_worker_cleanup)
    _WORKER_CTX["config"] = config
    _WORKER_CTX["runners"] = {}
    _WORKER_CTX["max_hp_map"] = _fighter_max_hp_map(config["data_dir"])


def _worker_get_runner(bot_idx: int) -> SandboxedBotWrapper | SubprocessBotRunner:
    runners = _WORKER_CTX["runners"]
    if bot_idx not in runners:
        cfg = _WORKER_CTX["config"]
        spec = cfg["specs"][bot_idx]
        uname = cfg["unique_names"][bot_idx]
        if cfg["isolated"]:
            r = SubprocessBotRunner(
                spec,
                required_track=cfg["track"],
                timeout_ms=cfg["timeout_ms"],
                max_illegal_actions=cfg["max_illegal_actions"],
            )
            if r.load_error is not None:
                r.close()
                raise RuntimeError(f"Worker failed to load '{spec}': {r.load_error}")
            r._override_name = uname
            runners[bot_idx] = r
        else:
            bot = load_bot_from_spec(spec)
            w = SandboxedBotWrapper(
                bot,
                timeout_ms=cfg["timeout_ms"],
                max_illegal_actions=cfg["max_illegal_actions"],
                display_name=uname,
            )
            runners[bot_idx] = w
    return runners[bot_idx]


def _worker_run_series(task: dict[str, Any]) -> dict[str, Any]:
    cfg = _WORKER_CTX["config"]
    max_hp_map = _WORKER_CTX["max_hp_map"]
    sid = int(task["sid"])
    first = int(task["first"])
    second = int(task["second"])
    home_fighter = str(task["home_fighter"])
    away_fighter = str(task["away_fighter"])
    seed = int(task["seed"])
    map_id = str(task["map_id"])
    wins_needed = int(task["wins_needed"])
    run_batch = int(task["run_batch"])
    output_dir = Path(cfg["output_dir"]) if cfg["output_dir"] else None
    replay_mode = str(cfg["replay_mode"])

    r_first = _worker_get_runner(first)
    r_second = _worker_get_runner(second)
    score = [0, 0]
    carry_qi: list[float | None] = [None, None]
    reason = "unresolved"
    round_records: list[dict[str, Any]] = []
    lat_samples: dict[str, list[float]] = {
        cfg["unique_names"][first]: [],
        cfg["unique_names"][second]: [],
    }

    for n in range(2 * wins_needed - 1):
        reverse = n % 2
        a, b = (second, first) if reverse else (first, second)
        ra, rb = (r_second, r_first) if reverse else (r_first, r_second)
        fighters = (away_fighter, home_fighter) if reverse else (home_fighter, away_fighter)
        qi_a, qi_b = (carry_qi[1], carry_qi[0]) if reverse else (carry_qi[0], carry_qi[1])
        rp = (
            output_dir / "replays" / f"s{sid}-r{n+1}.replay.json.gz"
            if (output_dir is not None and replay_mode != "none")
            else None
        )
        rec = _run_match_with_runners(
            ra,
            rb,
            *fighters,
            seed + n,
            cfg["obs_delay_frames"],
            rp is not None,
            rp,
            cfg["data_dir"],
            max_hp_map,
            p1_spec=cfg["public_specs"][a],
            p2_spec=cfg["public_specs"][b],
            map_id=map_id,
            replay_mode=replay_mode,
            initial_qi_p1=qi_a,
            initial_qi_p2=qi_b,
        )
        if reverse:
            carry_qi[1] = rec.p1_qi_end
            carry_qi[0] = rec.p2_qi_end
        else:
            carry_qi[0] = rec.p1_qi_end
            carry_qi[1] = rec.p2_qi_end
        if rp is not None and output_dir is not None:
            rec.replay_path = str(rp.relative_to(output_dir)).replace("\\", "/")
        rec.series_id = sid
        rec.round_number = n + 1
        round_records.append(asdict(rec))
        lat_samples[cfg["unique_names"][a]].extend(ra.latency.samples_ms)
        lat_samples[cfg["unique_names"][b]].extend(rb.latency.samples_ms)
        if rec.winner in (1, 2):
            score[(rec.winner - 1) ^ reverse] += 1
        if max(score) == wins_needed:
            reason = "series_won"
            break
        if rec.finish_reason.startswith(("technical_abort", "double_dq")):
            reason = rec.finish_reason
            break

    winner = score.index(wins_needed) + 1 if wins_needed in score else 0
    s_obj = SeriesResult(
        series_id=sid,
        p1_bot=cfg["unique_names"][first],
        p2_bot=cfg["unique_names"][second],
        seed=seed,
        score=score,
        winner=winner,
        finish_reason=reason,
        rounds=len(round_records),
        map_id=map_id,
        p1_fighter=home_fighter,
        p2_fighter=away_fighter,
        run_batch=run_batch,
    )
    return {
        "fixture_key": task["fixture_key"],
        "series": asdict(s_obj),
        "rounds": round_records,
        "latencies": lat_samples,
    }


def _fixture_key(
    p1_bot: str,
    p2_bot: str,
    p1_fighter: str,
    p2_fighter: str,
    map_id: str,
    seed: int,
) -> str:
    return f"{p1_bot}|{p2_bot}|{p1_fighter}|{p2_fighter}|{map_id}|{seed}"


def _check_archived_series(item: SeriesResult, rounds: list[MatchRecord], directory: Path,
                           rules: dict, replay_mode: str) -> None:
    """Reconstruct the BO3 from alternating sides before counting archived points."""
    needed = rules["series_wins"]
    limit = 2 * needed - 1
    if (type(item.series_id) is not int or item.series_id < 1
            or item.p1_bot == item.p2_bot or type(item.winner) is not int
            or type(item.rounds) is not int or not 1 <= item.rounds <= limit
            or len(rounds) != item.rounds or not isinstance(item.score, list)
            or any(type(x) is not int for x in item.score)):
        raise ValueError("Invalid archived series")
    score = [0, 0]
    qi = [rules["initial_qi"]] * 2
    bots = (item.p1_bot, item.p2_bot)
    fighters = (item.p1_fighter, item.p2_fighter)
    reason = "unresolved"
    for n, rec in enumerate(rounds):
        i = n % 2
        if (reason != "unresolved" or rec.series_id != item.series_id or rec.round_number != n + 1
                or rec.map_id != item.map_id or rec.seed != item.seed + n
                or (rec.p1_bot, rec.p2_bot) != (bots[i], bots[1-i])
                or (rec.p1_fighter, rec.p2_fighter) != (fighters[i], fighters[1-i])
                or (rec.p1_qi_start, rec.p2_qi_start) != (qi[i], qi[1-i])
                or type(rec.winner) is not int or rec.winner not in (0, 1, 2)
                or not isinstance(rec.finish_reason, str)):
            raise ValueError("Inconsistent archived round")
        qi[i], qi[1-i] = rec.p1_qi_end, rec.p2_qi_end
        if rec.replay_path or rec.replay_sha256 or replay_mode != "none":
            expected = f"replays/s{item.series_id}-r{n+1}.replay.json.gz"
            path = directory / expected
            if (rec.replay_path != expected or not path.resolve().is_relative_to(directory.resolve())
                    or not path.is_file() or compute_file_sha256(path) != rec.replay_sha256):
                raise ValueError("Missing replay or replay digest mismatch")
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                replay = json.load(stream)
            if (replay["seed"] != rec.seed or replay["map"]["map_id"] != rec.map_id
                    or replay["obs_delay_frames"] != DEFAULT_OBS_DELAY_FRAMES
                    or replay["mirror_p2"] is not True
                    or replay["initial_qi"] != [rec.p1_qi_start, rec.p2_qi_start]
                    or replay["adjudication"]["winner"] != rec.winner
                    or replay["adjudication"]["reason"] != rec.finish_reason
                    or len(replay["actions"]) != rec.total_frames
                    or any(replay[side]["bot_name"] != getattr(rec, side + "_bot")
                           or replay[side]["fighter_id"] != getattr(rec, side + "_fighter")
                           or not math.isclose(replay["stats"][side + "_qi"],
                                               getattr(rec, side + "_qi_end"), abs_tol=1e-4)
                           for side in ("p1", "p2"))):
                raise ValueError("Replay conflicts with archived round")
        if rec.finish_reason.startswith(("technical_abort", "double_dq")):
            if rec.winner or rec.finish_reason == "technical_abort_operator":
                raise ValueError("Invalid abort in completed fixture")
            reason = rec.finish_reason
        elif rec.winner:
            score[(rec.winner - 1) ^ i] += 1
            if max(score) == needed:
                reason = "series_won"
    winner = score.index(needed) + 1 if needed in score else 0
    if (item.score != score or item.winner != winner or item.finish_reason != reason
            or (reason == "unresolved" and len(rounds) != limit)):
        raise ValueError("Series verdict differs from archived rounds")


class TournamentRunner:
    """Runs fair full-matrix (4x4 = 16 fighter combinations x fixed-fighter Bot swap) round-robin
    tournaments across one or more maps with process isolation, optional multi-worker concurrency,
    checkpoint/resume, incremental merge, compact replays, and BT-Elo + 95% CI ratings.
    """

    def __init__(
        self,
        bots: Sequence[FighterBot | str],
        fighters: tuple[str, ...] = ROSTER,
        seeds_per_pair: int = 1,
        obs_delay_frames: int = DEFAULT_OBS_DELAY_FRAMES,
        timeout_ms: float = DECISION_TIMEOUT_MS,
        max_illegal_actions: int = 1,
        track: str = "open",
        max_env_steps: int | None = None,
        max_wall_sec: float | None = None,
        require_receipt: bool | None = None,
        isolated: bool | None = None,
        output_dir: str | Path | None = None,
        save_replays: int = 6,
        data_dir: str | Path | None = None,
        spec_labels: dict[str, str] | None = None,
        maps: str | Sequence[str] | None = None,
        workers: int = 1,
        replay_mode: str = "full",
        resume: bool = False,
        merge_from: str | Path | None = None,
        anchor: str | None = None,
        bootstrap: int = 400,
        event_id: str | None = None,
    ) -> None:
        if track not in {"pure_rl", "open"} or not fighters or len(bots) < 2 or any(f not in ROSTER for f in fighters):
            raise ValueError("Tournament requires two entrants and valid track/fighters")
        if obs_delay_frames != DEFAULT_OBS_DELAY_FRAMES or timeout_ms != DECISION_TIMEOUT_MS or max_illegal_actions != 1:
            raise ValueError("Tournament observation delay, decision deadline and action sanction are fixed")
        if len(set(fighters)) != len(fighters):
            raise ValueError("Roster contains duplicate fighters")
        if type(seeds_per_pair) is not int or seeds_per_pair <= 0:
            raise ValueError("seeds_per_pair must be a positive integer")
        if type(workers) is not int or workers <= 0:
            raise ValueError("workers must be a positive integer")
        if replay_mode not in {"full", "compact", "none"}:
            raise ValueError("replay_mode must be 'full', 'compact', or 'none'")
        if max_env_steps is not None or max_wall_sec is not None:
            raise ValueError("Training limits belong to a training job, not tournament admission")

        self.raw_entrants = list(bots)
        self.fighters = tuple(fighters)
        self.seeds_per_pair = seeds_per_pair
        self.obs_delay_frames = obs_delay_frames
        self.timeout_ms = timeout_ms
        self.max_illegal_actions = max_illegal_actions
        self.track = track
        self.require_receipt = track == "pure_rl" or bool(require_receipt)
        all_specs = all(isinstance(b, str) for b in self.raw_entrants)
        self.isolated = all_specs if isolated is None else (isolated and all_specs)
        self.output_dir = Path(output_dir) if output_dir else None
        self.data_dir = data_dir
        self.spec_labels = dict(spec_labels or {})
        self.maps = (
            (DEFAULT_MAP_ID,)
            if maps is None
            else resolve_map_pool(maps, data_dir=data_dir)
        )
        self.workers = workers
        self.replay_mode = "none" if (save_replays == 0 and replay_mode == "full") else replay_mode
        self.resume = bool(resume)
        self.merge_from = Path(merge_from) if merge_from else None
        self.anchor = anchor
        self.bootstrap = max(0, int(bootstrap))
        self.event_id = event_id

    def _load_merge_baseline(
        self,
        expected_ruleset: str,
        expected_fp: str,
    ) -> tuple[list[dict[str, Any]], list[SeriesResult], list[MatchRecord], int]:
        """Validate and load an existing tournament directory for incremental merging."""
        assert self.merge_from is not None
        lb_file = self.merge_from / "leaderboard.json"
        if not lb_file.is_file():
            raise ValueError(f"Merge source missing leaderboard.json: {self.merge_from}")
        raw = json.loads(lb_file.read_text(encoding="utf-8"))
        if (raw.get("status") != "finished" or not raw.get("series")
                or raw.get("total_series") != len(raw["series"])
                or raw.get("total_matches") != len(raw.get("matches", []))):
            raise ValueError("Incomplete merge archive")
        if raw.get("ruleset") != expected_ruleset:
            raise ValueError("Cannot merge tournaments with different ruleset_id")
        if raw.get("kernel_sha256") != _bvn_core.KERNEL_SHA256:
            raise ValueError("Cannot merge tournaments compiled with a different kernel_sha256")
        if raw.get("ruleset_fingerprint") != expected_fp:
            raise ValueError("Cannot merge tournaments with different ruleset_fingerprint")
        if raw.get("track") != self.track:
            raise ValueError(f"Cannot merge track={raw.get('track')} into track={self.track}")
        if raw.get("obs_delay_frames") != self.obs_delay_frames:
            raise ValueError("Cannot merge tournaments with different obs_delay_frames")

        if self.isolated and not raw.get("official"):
            raise ValueError("Cannot merge unofficial results into an official tournament")
        prev_entrants = list(raw.get("entrants") or [])
        if not prev_entrants or any(not e.get("spec") for e in prev_entrants):
            raise ValueError("Merge requires reproducible entrant specs")
        previous_meta = self.merge_from / "checkpoint.meta.json"
        if self.isolated and not previous_meta.is_file():
            raise ValueError("Missing official merge metadata")
        if previous_meta.is_file():
            baseline = json.loads(previous_meta.read_text(encoding="utf-8"))
            if ([(e["name"], e["spec"]) for e in prev_entrants]
                    != [(name, spec) for name, spec, _ in baseline["entrants"]]
                    or baseline["rules"] != expected_fp or baseline["track"] != self.track
                    or baseline["isolated"] != raw.get("official")
                    or baseline["replay_mode"] != raw.get("replay_mode")
                    or (baseline["replay_mode"] == "none") != (self.replay_mode == "none")):
                raise ValueError("Merge metadata differs from leaderboard")
            for name, spec, identity in baseline["entrants"]:
                if submission_identity(spec) != identity:
                    raise ValueError(f"Merge entrant artifacts changed: {name}")
            maps_dir = Path(self.data_dir or default_data_dir()) / "maps"
            available = {p.name: p for p in maps_dir.rglob("*.json")}
            for filename, digest in baseline["map_files"].items():
                if filename not in available or compute_file_sha256(available[filename]) != digest:
                    raise ValueError(f"Merge map changed: {filename}")
        prev_series: list[SeriesResult] = []
        max_batch = 1
        for s in raw.get("series", []):
            sd = dict(s)
            sd.setdefault("map_id", DEFAULT_MAP_ID)
            sd.setdefault("p1_fighter", "")
            sd.setdefault("p2_fighter", "")
            sd.setdefault("run_batch", 1)
            max_batch = max(max_batch, int(sd["run_batch"]))
            prev_series.append(SeriesResult(**sd))
        prev_matches: list[MatchRecord] = []
        for m in raw.get("matches", []):
            md = dict(m)
            md.setdefault("map_id", DEFAULT_MAP_ID)
            prev_matches.append(MatchRecord(**md))

        # Backfill series fighter labels from round 1 when merging legacy archives
        r1_lookup = {
            int(m.series_id): (m.p1_fighter, m.p2_fighter, m.map_id)
            for m in prev_matches
            if m.series_id is not None and m.round_number == 1
        }
        for s in prev_series:
            if (not s.p1_fighter or not s.p2_fighter) and s.series_id in r1_lookup:
                s.p1_fighter, s.p2_fighter, s.map_id = r1_lookup[s.series_id]

        groups: dict[int, list[MatchRecord]] = {}
        for rec in prev_matches:
            groups.setdefault(rec.series_id, []).append(rec)
        rules = competition_rules(self.data_dir)
        names = {e["name"] for e in prev_entrants}
        for item in prev_series:
            if item.p1_bot not in names or item.p2_bot not in names:
                raise ValueError("Unexpected merge entrant")
            rounds = sorted(groups.pop(item.series_id, []), key=lambda r: r.round_number)
            _check_archived_series(item, rounds, self.merge_from, rules, raw.get("replay_mode"))
        if groups:
            raise ValueError("Orphaned merge rounds")

        # Copy archived replay files into the new output_dir so merged archive stays self-contained
        if self.output_dir and self.output_dir.resolve() != self.merge_from.resolve():
            src_replays = self.merge_from / "replays"
            dst_replays = self.output_dir / "replays"
            if src_replays.is_dir():
                dst_replays.mkdir(parents=True, exist_ok=True)
                for rp in src_replays.glob("*.replay.json*"):
                    dst = dst_replays / rp.name
                    if not dst.exists():
                        shutil.copy2(rp, dst)

        return prev_entrants, prev_series, prev_matches, max_batch + 1

    def run(self, progress: Callable[[dict], None] | None = None,
            abort: Callable[[], bool] | None = None) -> dict[str, Any]:
        max_hp_map = _fighter_max_hp_map(self.data_dir)
        expected_ruleset = competition_rules(self.data_dir)["ruleset_id"]
        expected_fp = compute_ruleset_fingerprint(self.data_dir)
        runners: list[SandboxedBotWrapper | SubprocessBotRunner] = []
        receipts: dict[str, dict[str, Any]] = {}

        try:
            if (
                self.output_dir
                and self.output_dir.exists()
                and any(p.name!="league.pending" for p in self.output_dir.iterdir())
                and not self.resume
            ):
                raise ValueError("Tournament output directory must be empty (or pass resume=True)")

            # Load merge baseline first if requested, preserving prior entrants + new entrants
            merged_series: list[SeriesResult] = []
            merged_records: list[MatchRecord] = []
            run_batch = 1
            effective_entrants = list(self.raw_entrants)
            if self.merge_from is not None:
                if self.output_dir:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                prev_entrants, merged_series, merged_records, run_batch = self._load_merge_baseline(
                    expected_ruleset, expected_fp
                )
                existing_specs = [str(e["spec"]) for e in prev_entrants if e.get("spec")]
                if existing_specs:
                    combined: list[FighterBot | str] = list(existing_specs)
                    seen_specs = set(existing_specs)
                    for ent in self.raw_entrants:
                        if isinstance(ent, str) and ent in seen_specs:
                            continue
                        combined.append(ent)
                        if isinstance(ent, str):
                            seen_specs.add(ent)
                    effective_entrants = combined

            # 1. Instantiate / validate all entrants
            raw_names: list[str] = []
            spec_list: list[str | None] = []
            for entry in effective_entrants:
                if self.isolated:
                    assert isinstance(entry, str)
                    r = SubprocessBotRunner(
                        entry,
                        required_track=self.track,
                        timeout_ms=self.timeout_ms,
                        max_illegal_actions=self.max_illegal_actions,
                    )
                    if r.load_error is not None:
                        r.close()
                        raise ValueError(
                            f"Entrant '{entry}' failed pre-tournament validation ({self.track}): {r.load_error}"
                        )
                    runners.append(r)
                    raw_names.append(r.name)
                    spec_list.append(entry)
                else:
                    spec_str = entry if isinstance(entry, str) else None
                    bot = load_bot_from_spec(entry) if isinstance(entry, str) else entry
                    if self.track == "pure_rl":
                        if not isinstance(bot, OnnxPolicyBot) or bot.track != "pure_rl":
                            raise ValueError(
                                f"Entrant '{bot.name}' rejected by --track pure_rl "
                                f"(requires OnnxPolicyBot, got {type(bot).__name__})"
                            )
                    w = SandboxedBotWrapper(
                        bot,
                        timeout_ms=self.timeout_ms,
                        max_illegal_actions=self.max_illegal_actions,
                    )
                    runners.append(w)
                    raw_names.append(w.name)
                    spec_list.append(spec_str)

            # 2. Disambiguate duplicate names & verify training receipts
            unique_names = _ensure_unique_names(raw_names)
            if self.merge_from and unique_names[:len(prev_entrants)] != [e["name"] for e in prev_entrants]:
                raise ValueError("Merge would change archived bot names")
            for runner, uname, spec_str in zip(runners, unique_names, spec_list):
                if isinstance(runner, SubprocessBotRunner):
                    runner._override_name = uname
                else:
                    runner._display_name = uname
                if self.require_receipt:
                    if spec_str is None:
                        raise ValueError(
                            f"Entrant '{uname}' passed in-memory without path cannot be audited for pure_rl receipt"
                        )
                    receipts[uname] = verify_training_receipt(
                        spec_str,
                        expected_obs_delay=self.obs_delay_frames,
                        data_dir=self.data_dir,
                    )
                else:
                    receipts[uname] = _read_training_receipt(spec_str)

            if self.output_dir:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                if self.replay_mode != "none":
                    (self.output_dir / "replays").mkdir(exist_ok=True)

            # 3. Load completed fixtures from merge_from and/or resume checkpoint
            records: list[MatchRecord] = list(merged_records)
            series: list[SeriesResult] = list(merged_series)
            completed_keys: set[str] = {
                _fixture_key(s.p1_bot, s.p2_bot, s.p1_fighter, s.p2_fighter, s.map_id, s.seed)
                for s in series
            }
            if len(completed_keys) != len(series):
                raise ValueError("Duplicate merge fixture")
            latencies: dict[str, array] = {name: array("d") for name in unique_names}
            # Restore rough per-round latency samples for merged rounds when exact call stream wasn't stored
            for m in records:
                if m.p1_bot in latencies:
                    latencies[m.p1_bot].append(float(m.p1_avg_ms))
                if m.p2_bot in latencies:
                    latencies[m.p2_bot].append(float(m.p2_avg_ms))

            ckpt_path = self.output_dir / "checkpoint.jsonl" if self.output_dir else None
            if self.output_dir:
                meta = self.output_dir / "checkpoint.meta.json"
                maps_dir = Path(self.data_dir or default_data_dir()) / "maps"
                context = {
                    "rules": expected_fp, "track": self.track, "isolated": self.isolated,
                    "fighters": list(self.fighters), "seeds": self.seeds_per_pair,
                    "maps": list(self.maps), "replay_mode": self.replay_mode,
                    "map_files": {f.name: compute_file_sha256(f) for f in maps_dir.rglob("*.json")
                                  if f.stem in self.maps},
                    "entrants": [[name, self.spec_labels.get(spec, spec), submission_identity(spec)]
                                 for name, spec in zip(unique_names, spec_list)],
                    "baseline": compute_file_sha256(self.merge_from / "leaderboard.json")
                                if self.merge_from else None,
                }
                if self.event_id is not None:
                    context["event_id"]=self.event_id
                if self.resume and meta.exists():
                    if json.loads(meta.read_text(encoding="utf-8")) != context:
                        raise ValueError("Checkpoint configuration or bot artifacts changed")
                elif self.resume and (ckpt_path.exists() or (self.output_dir / "leaderboard.json").exists()):
                    raise ValueError("Missing checkpoint metadata, cannot verify resume configuration")
                else:
                    meta.write_text(json.dumps(context, ensure_ascii=False), encoding="utf-8")

            rules = competition_rules(self.data_dir)
            if self.resume and ckpt_path and ckpt_path.is_file():
                seen_ids = {s.series_id for s in series}
                # A crash may truncate the last write. Keep only fully committed lines
                # so the next append cannot concatenate two JSON objects.
                with ckpt_path.open("rb+") as stream:
                    for number, line in enumerate(iter(stream.readline, b""), 1):
                        if not line.endswith(b"\n"):
                            stream.seek(-len(line), 1)
                            stream.truncate()
                            break
                        try:
                            entry = json.loads(line)
                            item = SeriesResult(**entry["series"])
                            fk = _fixture_key(item.p1_bot, item.p2_bot, item.p1_fighter,
                                              item.p2_fighter, item.map_id, item.seed)
                            rounds = [MatchRecord(**m) for m in entry["rounds"]]
                            _check_archived_series(item, rounds, self.output_dir, rules, self.replay_mode)
                            samples = {name: array("d", vals) for name, vals in entry["latencies"].items()}
                            if (entry["fixture_key"] != fk or fk in completed_keys
                                    or item.series_id in seen_ids
                                    or not rounds or len(rounds) != item.rounds
                                    or any(m.series_id != item.series_id or m.round_number != i
                                           for i, m in enumerate(rounds, 1))
                                    or set(samples) != {item.p1_bot, item.p2_bot}
                                    or not samples.keys() <= latencies.keys()):
                                raise ValueError("Inconsistent series")
                        except (ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
                            raise ValueError(f"Invalid checkpoint line {number}") from exc
                        completed_keys.add(fk)
                        seen_ids.add(item.series_id)
                        series.append(item)
                        records.extend(rounds)
                        for name, vals in samples.items():
                            latencies[name].extend(vals)
                # Parallel workers append in completion order, unlike the published archive.
                series.sort(key=lambda s: s.series_id)
                records.sort(key=lambda m: (m.series_id or 0, m.round_number or 0))

            # 4. Build fixture schedule across maps x pairs x 4x4 fighters x seeds x mirror
            wins_needed = rules["series_wins"]
            next_sid = max((s.series_id for s in series), default=0) + 1
            pending_tasks: list[dict[str, Any]] = []
            fixtures = product(
                enumerate(self.maps),
                combinations(range(len(runners)), 2),
                enumerate(self.fighters),
                enumerate(self.fighters),
                range(self.seeds_per_pair),
                (False, True),
            )
            stride_per_map = len(self.fighters) * len(self.fighters) * self.seeds_per_pair * (2 * wins_needed - 1) + 100
            unmatched = completed_keys.copy()
            for (map_idx, map_id), (i, j), (ix, f1), (iy, f2), k, mirror in fixtures:
                low, high = sorted((ix, iy))
                pair_index = low * len(self.fighters) + high
                seed = (
                    1001
                    + map_idx * stride_per_map
                    + (pair_index * self.seeds_per_pair + k) * (2 * wins_needed - 1)
                )
                first, second = (j, i) if mirror else (i, j)
                home_fighter, away_fighter = (f2, f1) if mirror else (f1, f2)
                fk = _fixture_key(
                    unique_names[first],
                    unique_names[second],
                    home_fighter,
                    away_fighter,
                    map_id,
                    seed,
                )
                if fk in completed_keys:
                    unmatched.discard(fk)
                    continue
                pending_tasks.append(
                    {
                        "sid": next_sid,
                        "first": first,
                        "second": second,
                        "home_fighter": home_fighter,
                        "away_fighter": away_fighter,
                        "seed": seed,
                        "map_id": map_id,
                        "wins_needed": wins_needed,
                        "run_batch": run_batch,
                        "fixture_key": fk,
                    }
                )
                next_sid += 1

            if unmatched:
                raise ValueError("Archived fixture outside requested schedule")

            def append_checkpoint(payload: dict[str, Any]) -> None:
                if ckpt_path is not None:
                    with ckpt_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")

            use_parallel = (
                self.workers > 1
                and len(pending_tasks) > 1
                and all(s is not None for s in spec_list)
            )
            if use_parallel:
                # Close main-process runners before spawning workers to avoid idle duplicate subprocesses
                for r in runners:
                    r.close()
                runners.clear()
                public_specs = [
                    self.spec_labels.get(s, s) if s else None for s in spec_list
                ]
                worker_cfg = {
                    "specs": spec_list,
                    "public_specs": public_specs,
                    "unique_names": unique_names,
                    "isolated": self.isolated,
                    "track": self.track,
                    "timeout_ms": self.timeout_ms,
                    "max_illegal_actions": self.max_illegal_actions,
                    "obs_delay_frames": self.obs_delay_frames,
                    "data_dir": str(self.data_dir) if self.data_dir else None,
                    "output_dir": str(self.output_dir) if self.output_dir else None,
                    "replay_mode": self.replay_mode,
                }
                completed_in_pool: list[dict[str, Any]] = []
                with ProcessPoolExecutor(
                    max_workers=min(self.workers, len(pending_tasks)),
                    initializer=_worker_init,
                    initargs=(worker_cfg,),
                ) as pool:
                    pending_futs = {pool.submit(_worker_run_series, t): t for t in pending_tasks}
                    while pending_futs:
                        if abort and abort():
                            for f in pending_futs:
                                f.cancel()
                            break
                        done_futs, _ = wait(
                            pending_futs.keys(),
                            timeout=0.25,
                            return_when=FIRST_COMPLETED,
                        )
                        for fut in done_futs:
                            pending_futs.pop(fut, None)
                            if abort and abort():
                                continue
                            res_item = fut.result()
                            completed_in_pool.append(res_item)
                            append_checkpoint(res_item)
                            if progress:
                                s_info = res_item["series"]
                                total_fr = sum(int(r.get("total_frames", 0)) for r in res_item["rounds"])
                                progress(
                                    {
                                        "completed": len(series) + len(completed_in_pool),
                                        "total": len(series) + len(pending_tasks),
                                        "frame": total_fr,
                                        "series_id": s_info["series_id"],
                                        "round_number": s_info["rounds"],
                                        "series_score": s_info["score"],
                                        "p1_bot": s_info["p1_bot"],
                                        "p2_bot": s_info["p2_bot"],
                                        "p1_fighter": s_info["p1_fighter"],
                                        "p2_fighter": s_info["p2_fighter"],
                                        "map_id": s_info["map_id"],
                                        "seed": s_info["seed"],
                                    }
                                )
                completed_in_pool.sort(key=lambda x: int(x["series"]["series_id"]))
                for item in completed_in_pool:
                    series.append(SeriesResult(**item["series"]))
                    for md in item["rounds"]:
                        records.append(MatchRecord(**md))
                    for bname, vals in item["latencies"].items():
                        latencies[bname].extend(vals)
            else:
                for task in pending_tasks:
                    if abort and abort():
                        break
                    sid = int(task["sid"])
                    first = int(task["first"])
                    second = int(task["second"])
                    home_fighter = str(task["home_fighter"])
                    away_fighter = str(task["away_fighter"])
                    seed = int(task["seed"])
                    map_id = str(task["map_id"])
                    score = [0, 0]
                    carry_qi: list[float | None] = [None, None]
                    reason = "unresolved"
                    round_recs: list[MatchRecord] = []
                    round_lats: dict[str, list[float]] = {
                        unique_names[first]: [],
                        unique_names[second]: [],
                    }
                    for n in range(2 * wins_needed - 1):
                        if abort and abort():
                            reason = "technical_abort_operator"
                            break
                        reverse = n % 2
                        a, b = (second, first) if reverse else (first, second)
                        fighters = (
                            (away_fighter, home_fighter) if reverse else (home_fighter, away_fighter)
                        )
                        qi_a, qi_b = (carry_qi[1], carry_qi[0]) if reverse else (carry_qi[0], carry_qi[1])
                        rp = (
                            self.output_dir / "replays" / f"s{sid}-r{n+1}.replay.json.gz"
                            if (self.output_dir is not None and self.replay_mode != "none")
                            else None
                        )
                        rec = _run_match_with_runners(
                            runners[a],
                            runners[b],
                            *fighters,
                            seed + n,
                            self.obs_delay_frames,
                            rp is not None,
                            rp,
                            self.data_dir,
                            max_hp_map,
                            self.spec_labels.get(spec_list[a], spec_list[a]) if spec_list[a] else None,
                            self.spec_labels.get(spec_list[b], spec_list[b]) if spec_list[b] else None,
                            progress=(
                                lambda state: progress(
                                    dict(
                                        state,
                                        completed=len(series), total=len(completed_keys)+len(pending_tasks),
                                        series_id=sid,
                                        round_number=n + 1,
                                        series_score=list(score),
                                        map_id=map_id,
                                    )
                                )
                            )
                            if progress
                            else None,
                            abort=abort,
                            map_id=map_id,
                            replay_mode=self.replay_mode,
                            initial_qi_p1=qi_a,
                            initial_qi_p2=qi_b,
                        )
                        if reverse:
                            carry_qi[1] = rec.p1_qi_end
                            carry_qi[0] = rec.p2_qi_end
                        else:
                            carry_qi[0] = rec.p1_qi_end
                            carry_qi[1] = rec.p2_qi_end
                        if rp is not None and self.output_dir is not None:
                            rec.replay_path = str(rp.relative_to(self.output_dir)).replace("\\", "/")
                        rec.series_id, rec.round_number = sid, n + 1
                        records.append(rec)
                        round_recs.append(rec)
                        for index in (a, b):
                            samps = list(runners[index].latency.samples_ms)
                            latencies[unique_names[index]].extend(samps)
                            round_lats[unique_names[index]].extend(samps)
                        if rec.winner in (1, 2):
                            score[(rec.winner - 1) ^ reverse] += 1
                        if max(score) == wins_needed:
                            reason = "series_won"
                            break
                        if rec.finish_reason.startswith(("technical_abort", "double_dq")):
                            reason = rec.finish_reason
                            break
                    winner = score.index(wins_needed) + 1 if wins_needed in score else 0
                    s_obj = SeriesResult(
                        series_id=sid,
                        p1_bot=unique_names[first],
                        p2_bot=unique_names[second],
                        seed=seed,
                        score=score,
                        winner=winner,
                        finish_reason=reason,
                        rounds=len(round_recs),
                        map_id=map_id,
                        p1_fighter=home_fighter,
                        p2_fighter=away_fighter,
                        run_batch=run_batch,
                    )
                    series.append(s_obj)
                    if not (abort and abort()):
                        append_checkpoint(
                            {
                                "fixture_key": task["fixture_key"],
                                "series": asdict(s_obj),
                                "rounds": [asdict(r) for r in round_recs],
                                "latencies": round_lats,
                            }
                        )

            # 5. Compute leaderboard, order-invariant BT-Elo, 95% CIs, tie groups & diagnostics
            leaderboard = self._compute_leaderboard(unique_names, records, receipts, latencies)
            decided = [r for r in series if r.winner]
            bt_rows = [
                {
                    "stratum": (r.map_id, r.seed),
                    "a": r.p1_bot,
                    "b": r.p2_bot,
                    "score": 1.0 if r.winner == 1 else 0.0,
                }
                for r in decided
            ]
            bt_ci = compute_bt_with_ci(
                bt_rows,
                unique_names,
                anchor=self.anchor,
                base_elo=1500.0,
                bootstrap=self.bootstrap,
                seed=0,
            )
            auto_anchor = self.anchor
            if auto_anchor is None:
                for cand in ("COM_VeryHard", "COM_Hell"):
                    if cand in unique_names:
                        auto_anchor = cand
                        break
            anchored_ci = (
                bt_ci
                if (auto_anchor is not None and auto_anchor == self.anchor)
                else (
                    compute_bt_with_ci(
                        bt_rows,
                        unique_names,
                        anchor=auto_anchor,
                        base_elo=0.0,
                        bootstrap=self.bootstrap,
                        seed=0,
                    )
                    if auto_anchor is not None
                    else None
                )
            )
            match_dicts = [asdict(r) for r in records]
            tactical_profiles = compute_tactical_profiles(match_dicts, unique_names)
            fighter_matrix = compute_4x4_fighter_matrix(match_dicts, fighters=self.fighters)

            for row in leaderboard:
                name = row["bot"]
                played = [r for r in series if name in (r.p1_bot, r.p2_bot)]
                victories = sum((r.p1_bot if r.winner == 1 else r.p2_bot) == name for r in played if r.winner)
                losses = sum(bool(r.winner) for r in played) - victories
                ci_info = bt_ci["ratings"].get(name, {})
                anc_info = anchored_ci["ratings"].get(name, {}) if anchored_ci else {}
                bt_val = ci_info.get("rating")
                if bt_val is None:
                    bt_val = 0.0 if bt_ci["anchor"] else 1500.0
                row.update(
                    round_wins=row["wins"],
                    round_losses=row["losses"],
                    round_draws=row["draws"],
                    round_score_rate=row["score_rate"],
                    wins=victories,
                    losses=losses,
                    draws=0,
                    unresolved_series=len(played) - victories - losses,
                    score_rate=round(100 * victories / max(1, len(played)), 2),
                    bt_elo=bt_val,
                    elo=bt_val,
                    bt_ci_low=ci_info.get("low"),
                    bt_ci_high=ci_info.get("high"),
                    stat_rank=bt_ci["stat_rank"].get(name),
                    tie_group=bt_ci["tie_group_id"].get(name),
                    anchor_bot=anchored_ci["anchor"] if anchored_ci else None,
                    anchored_elo=anc_info.get("rating"),
                    anchored_ci_low=anc_info.get("low"),
                    anchored_ci_high=anc_info.get("high"),
                    tactical_profile=tactical_profiles.get(name, {}),
                )
                row["win_rate"] = row["score_rate"]
            rank_leaderboard(leaderboard)
            h2h_matrix = self._compute_h2h_matrix(unique_names, decided)
            all_maps_used = sorted({s.map_id for s in series} | set(self.maps))
            result = {
                **({"event_id":self.event_id} if self.event_id else {}),
                "ruleset": expected_ruleset,
                "kernel_sha256": _bvn_core.KERNEL_SHA256,
                "ruleset_fingerprint": expected_fp,
                "status": "aborted" if abort and abort() else "finished",
                "total_series": len(series),
                "series": [asdict(r) for r in series],
                "track": self.track,
                "isolated_processes": self.isolated,
                "official": self.isolated,
                "obs_delay_frames": self.obs_delay_frames,
                "fighters": list(self.fighters),
                "maps": all_maps_used,
                "replay_mode": self.replay_mode,
                "workers": self.workers,
                "seeds_per_pair": self.seeds_per_pair,
                "series_per_pair": len(self.fighters) * len(self.fighters) * 2 * self.seeds_per_pair * len(self.maps),
                "total_matches": len(records),
                "entrants": [
                    {"name": uname, "spec": self.spec_labels.get(s, s) if s else s}
                    for uname, s in zip(unique_names, spec_list)
                ],
                "leaderboard": leaderboard,
                "h2h_matrix": h2h_matrix,
                "bt_stats": {
                    "anchor": bt_ci["anchor"],
                    "bootstrap_samples": bt_ci["bootstrap_samples"],
                    "tie_groups": bt_ci["tie_groups"],
                    "adjacent_diffs": bt_ci["diffs"],
                },
                "fighter_matchup_matrix": fighter_matrix,
                "tactical_profiles": tactical_profiles,
                "matches": match_dicts,
            }
            if self.anchor == STRONG and STRONG in unique_names:
                rank_final_elo(leaderboard, result["series"])
                result.update(rating_system="elo", elo_anchor=STRONG, elo_k=16, elo_shuffle_seed=42)
            if self.output_dir:
                (self.output_dir / "leaderboard.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                (self.output_dir / "leaderboard.md").write_text(
                    self.format_markdown(leaderboard, h2h_matrix), encoding="utf-8"
                )
                with gzip.open(self.output_dir / "matches.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as fh:
                    for md in match_dicts:
                        fh.write(json.dumps(md, ensure_ascii=False, separators=(",", ":")) + "\n")
            return result
        finally:
            for r in runners:
                r.close()

    def _compute_leaderboard(
        self,
        names: list[str],
        records: list[MatchRecord],
        receipts: dict[str, dict[str, Any]],
        latencies: dict[str, array],
    ) -> list[dict[str, Any]]:
        agg: dict[str, dict[str, Any]] = {
            name: {
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "games": 0,
                "ko_kills": 0,
                "ko_deaths": 0,
                "timeout_wins": 0,
                "hp_rem_sum": 0.0,
                "hp_lost_sum": 0.0,
                "dmg_sum": 0.0,
                "hits_sum": 0,
                "max_combo": 0,
                "blocks_sum": 0,
                "ghost_steps_sum": 0,
                "escapes_sum": 0,
                "counters_sum": 0,
                "guard_breaks_sum": 0,
                "timeouts": 0,
                "illegal_actions": 0,
                "dq_count": 0,
                "fighter_scores": {f: [] for f in self.fighters},
            }
            for name in names
        }

        for r in records:
            sides = [
                (
                    r.p1_bot,
                    r.p1_fighter,
                    r.p1_hp_rem_pct,
                    r.p1_hp_lost,
                    r.p1_ko_kill,
                    r.p2_ko_kill,
                    r.p1_damage_dealt,
                    r.p1_hits_landed,
                    r.p1_max_combo,
                    r.p1_blocks,
                    r.p1_ghost_steps,
                    r.p1_escapes,
                    r.p1_counters,
                    r.p1_guard_breaks,
                    r.p1_timeouts,
                    r.p1_illegal_actions,
                    r.p1_dq,
                ),
                (
                    r.p2_bot,
                    r.p2_fighter,
                    r.p2_hp_rem_pct,
                    r.p2_hp_lost,
                    r.p2_ko_kill,
                    r.p1_ko_kill,
                    r.p2_damage_dealt,
                    r.p2_hits_landed,
                    r.p2_max_combo,
                    r.p2_blocks,
                    r.p2_ghost_steps,
                    r.p2_escapes,
                    r.p2_counters,
                    r.p2_guard_breaks,
                    r.p2_timeouts,
                    r.p2_illegal_actions,
                    r.p2_dq,
                ),
            ]
            for side_idx, (
                bname,
                fname,
                hp_pct,
                hp_lost,
                ko_kill,
                ko_death,
                dmg,
                hits,
                combo,
                blocks,
                ghosts,
                escapes,
                counters,
                gbreaks,
                to_cnt,
                ill_cnt,
                dq_flag,
            ) in enumerate(sides):
                s = agg[bname]
                s["games"] += 1
                s["hp_rem_sum"] += hp_pct
                s["hp_lost_sum"] += hp_lost
                s["ko_kills"] += int(ko_kill)
                s["ko_deaths"] += int(ko_death)
                s["dmg_sum"] += dmg
                s["hits_sum"] += hits
                s["max_combo"] = max(s["max_combo"], combo)
                s["blocks_sum"] += blocks
                s["ghost_steps_sum"] += ghosts
                s["escapes_sum"] += escapes
                s["counters_sum"] += counters
                s["guard_breaks_sum"] += gbreaks
                s["timeouts"] += to_cnt
                s["illegal_actions"] += ill_cnt
                s["dq_count"] += int(dq_flag)

                if r.winner == 0 and r.finish_reason != "double_ko":
                    continue
                if r.winner == 0:
                    sc = 0.5
                    s["draws"] += 1
                elif (side_idx == 0 and r.winner == 1) or (side_idx == 1 and r.winner == 2):
                    sc = 1.0
                    s["wins"] += 1
                    if r.finish_reason == "timeout":
                        s["timeout_wins"] += 1
                else:
                    sc = 0.0
                    s["losses"] += 1
                s["fighter_scores"].setdefault(fname, []).append(sc)

        rows: list[dict[str, Any]] = []
        for name in names:
            s = agg[name]
            g = max(1, s["games"])  # All played rounds count for telemetry.
            scored = s["wins"] + s["losses"] + s["draws"]
            score_rate = (s["wins"] + 0.5 * s["draws"]) / max(1, scored) * 100.0
            per_f: dict[str, float | None] = {}
            for f in self.fighters:
                vals = s["fighter_scores"].get(f, [])
                per_f[f] = round(sum(vals) / len(vals) * 100.0, 1) if vals else None
            weakest = min((v for v in per_f.values() if v is not None), default=None)
            samples = np.frombuffer(latencies[name], dtype=np.float64)
            p99_ms = float(np.percentile(samples, 99)) if samples.size else 0.0
            rec = receipts.get(name, {})
            avg_dmg = s["dmg_sum"] / g
            avg_hp_lost = s["hp_lost_sum"] / g
            kd_ratio = s["ko_kills"] / max(1, s["ko_deaths"])

            rows.append(
                {
                    "bot": name,
                    "score_rate": round(score_rate, 2),
                    "win_rate": round(score_rate, 2),
                    "bt_elo": 1500.0,
                    "elo": 1500.0,
                    "wins": s["wins"],
                    "losses": s["losses"],
                    "draws": s["draws"],
                    "unresolved_rounds": s["games"] - scored,
                    "ko_kills": s["ko_kills"],
                    "ko_deaths": s["ko_deaths"],
                    "kd_ratio": round(kd_ratio, 2),
                    "timeout_wins": s["timeout_wins"],
                    "avg_hp_rem_pct": round(s["hp_rem_sum"] / g, 1),
                    "total_damage_dealt": round(s["dmg_sum"], 1),
                    "total_hp_lost": round(s["hp_lost_sum"], 1),
                    "avg_damage": round(avg_dmg, 1),
                    "avg_hp_lost": round(avg_hp_lost, 1),
                    "net_hp_diff": round(avg_dmg - avg_hp_lost, 1),
                    "total_hits_landed": s["hits_sum"],
                    "total_blocks": s["blocks_sum"],
                    "total_ghost_steps": s["ghost_steps_sum"],
                    "total_escapes": s["escapes_sum"],
                    "total_counters": s["counters_sum"],
                    "total_guard_breaks": s["guard_breaks_sum"],
                    "weakest_fighter_wr": weakest,
                    "per_fighter_wr": per_f,
                    "best_combo": s["max_combo"],
                    "decision_calls": int(samples.size),
                    "avg_latency_ms": round(float(samples.mean()), 3) if samples.size else 0.0,
                    "p99_latency_ms": round(p99_ms, 3),
                    "timeouts": s["timeouts"],
                    "illegal_actions": s["illegal_actions"],
                    "dq_count": s["dq_count"],
                    "training_env_steps": rec.get("total_env_steps"),
                    "training_wall_sec": rec.get("wall_seconds"),
                }
            )

        # Primary ranking: deterministic total score_rate, then order-invariant bt_elo, then avg_hp_rem_pct
        rows.sort(
            key=lambda x: (x["score_rate"], x["bt_elo"], x["avg_hp_rem_pct"]),
            reverse=True,
        )
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return rows

    def _compute_h2h_matrix(
        self, names: list[str], records: Sequence[MatchRecord | SeriesResult]
    ) -> dict[str, dict[str, float]]:
        scores: dict[str, dict[str, list[float]]] = {a: {b: [] for b in names} for a in names}
        for r in records:
            s1 = 1.0 if r.winner == 1 else (0.0 if r.winner == 2 else 0.5)
            scores[r.p1_bot][r.p2_bot].append(s1)
            scores[r.p2_bot][r.p1_bot].append(1.0 - s1)
        matrix: dict[str, dict[str, float]] = {}
        for a in names:
            matrix[a] = {}
            for b in names:
                if a == b or not scores[a][b]:
                    matrix[a][b] = -1.0
                else:
                    matrix[a][b] = round(sum(scores[a][b]) / len(scores[a][b]) * 100.0, 1)
        return matrix

    @staticmethod
    def format_markdown(
        leaderboard: list[dict[str, Any]],
        h2h_matrix: dict[str, dict[str, float]] | None = None,
    ) -> str:
        has_ci = any(r.get("bt_ci_low") is not None and r.get("bt_ci_high") is not None for r in leaderboard)
        lines = [
            "# BVN AI Arena Leaderboard",
            "",
            (
                "| Rank (Stat) | Bot | Score% | BT-Elo (95% CI) | BO3 W-L-D | Unresolved BO3 | KO Kills/Deaths | Avg DMG / HP Lost | Net HP | Weakest% | Max Combo | Avg / P99 (ms) |"
                if has_ci
                else "| Rank | Bot | Score% | BT-Elo | BO3 W-L-D | Unresolved BO3 | KO Kills/Deaths | Avg DMG / HP Lost | Net HP | Weakest% | Max Combo | Avg / P99 (ms) |"
            ),
            "|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        def percent(value):
            return "—" if value is None else f"{value:.1f}%"

        final_elo = bool(leaderboard and leaderboard[0].get("elo_anchor"))
        if final_elo:
            lines[2] = lines[2].replace("Rank (Stat)", "Rank").replace("BT-Elo (95% CI)", "Elo (Strong = 0)").replace("BT-Elo", "Elo (Strong = 0)")
        for r in leaderboard:
            rank_txt = (
                f"{r['rank']} (T{r['stat_rank']})"
                if (has_ci and r.get("stat_rank") is not None)
                else str(r["rank"])
            )
            elo_txt = (
                f"{r['bt_elo']:.1f} [{r['bt_ci_low']:.0f}, {r['bt_ci_high']:.0f}]"
                if (has_ci and r.get("bt_ci_low") is not None and r.get("bt_ci_high") is not None)
                else f"{r['bt_elo']:.1f}"
            )
            if final_elo:
                elo_txt = f"{r['elo']:+.1f}" if r["elo"] is not None else "—"
                rank_txt = str(r["rank"] or "—")
            lines.append(
                f"| {rank_txt} | {r['bot']} | {r['score_rate']:.2f}% | {elo_txt} | "
                f"{r['wins']}-{r['losses']}-{r['draws']} | {r.get('unresolved_series', '—')} | "
                f"{r['ko_kills']}/{r['ko_deaths']} | "
                f"{r['avg_damage']:.1f} / {r['avg_hp_lost']:.1f} | {r['net_hp_diff']:+.1f} | "
                f"{percent(r['weakest_fighter_wr'])} | {r.get('best_combo', r.get('max_combo', 0))} | "
                f"{r['avg_latency_ms']:.3f} / {r['p99_latency_ms']:.3f} |"
            )

        if leaderboard and leaderboard[0].get("per_fighter_wr"):
            fighters = list(leaderboard[0]["per_fighter_wr"].keys())
            lines.extend(["", "## Per-Fighter Score Rate (%)", ""])
            lines.append("| Bot | " + " | ".join(fighters) + " | Weakest |")
            lines.append("|---|" + "|".join(["---:"] * (len(fighters) + 1)) + "|")
            for r in leaderboard:
                vals = [percent(r["per_fighter_wr"].get(f)) for f in fighters]
                lines.append(f"| {r['bot']} | " + " | ".join(vals) + f" | {percent(r['weakest_fighter_wr'])} |")

        if h2h_matrix:
            ordered = [r["bot"] for r in leaderboard]
            lines.extend(["", "## Head-to-Head Score Matrix (%)", ""])
            lines.append("| Bot \\ vs | " + " | ".join(ordered) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(ordered)) + "|")
            for a in ordered:
                cells = [
                    "—" if a == b or h2h_matrix.get(a, {}).get(b, -1.0) < 0 else f"{h2h_matrix[a][b]:.1f}%"
                    for b in ordered
                ]
                lines.append(f"| {a} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"
