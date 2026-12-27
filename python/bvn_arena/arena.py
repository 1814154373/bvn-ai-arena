from __future__ import annotations

from array import array
import gzip
import json
import math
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
from .constants import RULES, DECISION_TIMEOUT_MS, competition_rules, DEFAULT_OBS_DELAY_FRAMES, ROSTER, default_data_dir
from .env import BvnDualEnv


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
) -> MatchRecord:
    env = BvnDualEnv(
        p1_fighter=p1_fighter,
        p2_fighter=p2_fighter,
        data_dir=data_dir,
        obs_delay_frames=obs_delay_frames,
        mirror_p2=True,
        record_replay=record_replay or (replay_output_path is not None),
        seed=seed,
    )
    w1.reset_match_stats()
    w2.reset_match_stats()

    o1, o2 = env.reset(seed=seed)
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
    if replay_output_path is not None:
        rp = Path(replay_output_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        replay = json.loads(env.export_replay_json(w1.name, w2.name))
        replay["stats"].update(winner=winner, finish_reason=reason)
        replay["kernel_sha256"] = _bvn_core.KERNEL_SHA256
        replay["ruleset_fingerprint"] = compute_ruleset_fingerprint(data_dir)
        replay["adjudication"] = {"winner": winner, "reason": reason,
                                  "p1_dq": w1.disqualified, "p2_dq": w2.disqualified}
        for key, spec, runner in (("p1", p1_spec, w1), ("p2", p2_spec, w2)):
            replay[key]["bot_spec"] = spec
            replay[key]["artifact_sha256"] = (runner.artifact_sha256 if isinstance(runner, SubprocessBotRunner)
                                               else submission_identity(spec))
            replay["adjudication"][key] = {"reason": runner.disqualify_reason,
                "decision_calls": runner.latency.calls, "timeouts": runner.latency.timeouts,
                "illegal_actions": runner.latency.illegal_actions, "max_ms": runner.latency.max_ms}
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


class TournamentRunner:
    """Runs fair full-matrix (4x4 = 16 fighter combinations x fixed-fighter Bot swap) round-robin
    tournaments with process isolation, order-invariant Bradley-Terry Elo, and rich diagnostics.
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
    ) -> None:
        if track not in {"pure_rl", "open"} or not fighters or len(bots) < 2 or any(f not in ROSTER for f in fighters):
            raise ValueError("Tournament requires two entrants and valid track/fighters")
        if obs_delay_frames != DEFAULT_OBS_DELAY_FRAMES or timeout_ms != DECISION_TIMEOUT_MS or max_illegal_actions != 1:
            raise ValueError("Tournament observation delay, decision deadline and action sanction are fixed")
        if len(set(fighters)) != len(fighters):
            raise ValueError("Roster contains duplicate fighters")
        self.raw_entrants = list(bots)
        self.fighters = tuple(fighters)
        if type(seeds_per_pair) is not int or seeds_per_pair <= 0:
            raise ValueError("seeds_per_pair must be a positive integer")
        self.seeds_per_pair = seeds_per_pair
        self.obs_delay_frames = obs_delay_frames
        self.timeout_ms = timeout_ms
        self.max_illegal_actions = max_illegal_actions
        self.track = track
        if max_env_steps is not None or max_wall_sec is not None:
            raise ValueError("Training limits belong to a training job, not tournament admission")
        self.require_receipt = track == "pure_rl" or bool(require_receipt)
        # Default to true OS subprocess isolation whenever all entrants are passed as specs (str)
        all_specs = all(isinstance(b, str) for b in self.raw_entrants)
        self.isolated = all_specs if isolated is None else (isolated and all_specs)
        self.output_dir = Path(output_dir) if output_dir else None
        self.data_dir = data_dir
        self.spec_labels = dict(spec_labels or {})

    def run(self, progress: Callable[[dict], None] | None = None,
            abort: Callable[[], bool] | None = None) -> dict[str, Any]:
        max_hp_map = _fighter_max_hp_map(self.data_dir)
        runners: list[SandboxedBotWrapper | SubprocessBotRunner] = []
        receipts: dict[str, dict[str, Any]] = {}

        try:
            if self.output_dir and self.output_dir.exists() and any(self.output_dir.iterdir()):
                raise ValueError("Tournament output directory must be empty")

            # 1. Instantiate all runners (isolated subprocess or in-process) and enforce track rules
            raw_names: list[str] = []
            spec_list: list[str | None] = []
            for entry in self.raw_entrants:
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

            # 2. Disambiguate duplicate names so stats NEVER silently merge & enforce receipts
            unique_names = _ensure_unique_names(raw_names)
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
                (self.output_dir / "replays").mkdir(exist_ok=True)

            # Each fixture has a mirrored series. Within a series each bot keeps
            # its character and alternates side, including on the deciding round.
            records: list[MatchRecord] = []
            # Weight each decision once, even in short forfeits and unresolved rounds.
            latencies = {name: array("d") for name in unique_names}
            series: list[SeriesResult] = []
            wins_needed = competition_rules(self.data_dir)["series_wins"]
            fixtures = product(combinations(range(len(runners)), 2),
                               enumerate(self.fighters), enumerate(self.fighters),
                               range(self.seeds_per_pair), (False, True))
            for (i, j), (ix, f1), (iy, f2), k, mirror in fixtures:
                if abort and abort():
                    break
                # Pair selection and side independently: all four allocations of
                # two different characters must see the same world/round seeds.
                # Allocate disjoint round blocks for each unordered pair and k.
                low, high = sorted((ix, iy))
                pair_index = low * len(self.fighters) + high
                seed = 1001 + (pair_index * self.seeds_per_pair + k) * (2 * wins_needed - 1)
                first, second = (j, i) if mirror else (i, j)
                # Mirror sides, not character ownership: both series compare
                # the same two bot/fighter pairs on identical round seeds.
                home_fighter, away_fighter = (f2, f1) if mirror else (f1, f2)
                sid = len(series) + 1
                score = [0, 0]
                reason = "unresolved"
                for n in range(2 * wins_needed - 1):
                    if abort and abort():
                        reason = "technical_abort_operator"
                        break
                    reverse = n % 2
                    a, b = (second, first) if reverse else (first, second)
                    fighters = ((away_fighter, home_fighter) if reverse
                                else (home_fighter, away_fighter))
                    rp = (self.output_dir / "replays" / f"s{sid}-r{n+1}.replay.json.gz"
                          if self.output_dir else None)
                    rec = _run_match_with_runners(
                        runners[a], runners[b], *fighters, seed+n,
                        self.obs_delay_frames, rp is not None, rp,
                        self.data_dir, max_hp_map,
                        self.spec_labels.get(spec_list[a], spec_list[a]) if spec_list[a] else None,
                        self.spec_labels.get(spec_list[b], spec_list[b]) if spec_list[b] else None,
                        progress=(lambda state: progress(dict(state, series_id=sid, round_number=n+1,
                                                             series_score=list(score)))) if progress else None,
                        abort=abort,
                    )
                    if rp is not None:
                        rec.replay_path = str(rp.relative_to(self.output_dir)).replace("\\", "/")
                    rec.series_id, rec.round_number = sid, n + 1
                    records.append(rec)
                    for index in (a, b):
                        latencies[unique_names[index]].extend(runners[index].latency.samples_ms)
                    if rec.winner in (1, 2):
                        score[(rec.winner - 1) ^ reverse] += 1
                    if max(score) == wins_needed:
                        reason = "series_won"
                        break
                    if rec.finish_reason.startswith(("technical_abort", "double_dq")):
                        reason = rec.finish_reason
                        break
                winner = score.index(wins_needed) + 1 if wins_needed in score else 0
                rounds_played = sum(1 for r in records if r.series_id == sid)
                series.append(SeriesResult(sid, unique_names[first], unique_names[second],
                                           seed, score, winner, reason, rounds_played))

            leaderboard = self._compute_leaderboard(unique_names, records, receipts, latencies)
            decided = [r for r in series if r.winner]
            elo = compute_bradley_terry_elo(unique_names, decided)
            for row in leaderboard:
                name = row["bot"]
                played = [r for r in series if name in (r.p1_bot, r.p2_bot)]
                victories = sum((r.p1_bot if r.winner == 1 else r.p2_bot) == name for r in played if r.winner)
                losses = sum(bool(r.winner) for r in played) - victories
                row.update(round_wins=row["wins"], round_losses=row["losses"], round_draws=row["draws"],
                           round_score_rate=row["score_rate"], wins=victories, losses=losses, draws=0,
                           unresolved_series=len(played)-victories-losses,
                           score_rate=round(100 * victories / max(1, victories+losses), 2),
                           bt_elo=elo[name], elo=elo[name])
                row["win_rate"] = row["score_rate"]
            leaderboard.sort(key=lambda r: (-r["score_rate"], -r["bt_elo"], r["bot"]))
            for index, row in enumerate(leaderboard):
                tied = index and (row["score_rate"], row["bt_elo"]) == (
                    leaderboard[index-1]["score_rate"], leaderboard[index-1]["bt_elo"])
                row["rank"] = leaderboard[index-1]["rank"] if tied else index+1
            h2h_matrix = self._compute_h2h_matrix(unique_names, decided)
            result = {
                "ruleset": competition_rules(self.data_dir)["ruleset_id"],
                "kernel_sha256": _bvn_core.KERNEL_SHA256,
                "ruleset_fingerprint": compute_ruleset_fingerprint(self.data_dir),
                "status": "aborted" if abort and abort() else "finished",
                "total_series": len(series),
                "series": [asdict(r) for r in series],
                "track": self.track,
                "isolated_processes": self.isolated,
                "official": self.isolated,
                "obs_delay_frames": self.obs_delay_frames,
                "fighters": list(self.fighters),
                "seeds_per_pair": self.seeds_per_pair,
                "series_per_pair": len(self.fighters) * len(self.fighters) * 2 * self.seeds_per_pair,
                "total_matches": len(records),
                "entrants": [
                    {"name": uname, "spec": self.spec_labels.get(s, s) if s else s}
                    for uname, s in zip(unique_names, spec_list)
                ],
                "leaderboard": leaderboard,
                "h2h_matrix": h2h_matrix,
                "matches": [asdict(r) for r in records],
            }
            if self.output_dir:
                (self.output_dir / "leaderboard.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                (self.output_dir / "leaderboard.md").write_text(
                    self.format_markdown(leaderboard, h2h_matrix), encoding="utf-8"
                )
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
        lines = [
            "# BVN AI Arena Leaderboard",
            "",
            "| Rank | Bot | Score% | BT-Elo | BO3 W-L-D | Unresolved BO3 | KO Kills/Deaths | Avg DMG / HP Lost | Net HP | Weakest% | Max Combo | Avg / P99 (ms) |",
            "|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        def percent(value):
            return "—" if value is None else f"{value:.1f}%"

        for r in leaderboard:
            lines.append(
                f"| {r['rank']} | {r['bot']} | {r['score_rate']:.2f}% | {r['bt_elo']:.1f} | "
                f"{r['wins']}-{r['losses']}-{r['draws']} | {r.get('unresolved_series', '—')} | "
                f"{r['ko_kills']}/{r['ko_deaths']} | "
                f"{r['avg_damage']:.1f} / {r['avg_hp_lost']:.1f} | {r['net_hp_diff']:+.1f} | "
                f"{percent(r['weakest_fighter_wr'])} | {r['best_combo']} | "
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
