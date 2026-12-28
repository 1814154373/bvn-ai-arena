from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .arena import TournamentRunner, play_match
from .bot_api import SubprocessBotRunner, historical_submission_reason
from .budget import verify_training_receipt
from .constants import (
    DECISION_TIMEOUT_MS,
    DEFAULT_OBS_DELAY_FRAMES,
    NUM_ACTIONS,
    ROSTER,
    resolve_map_pool,
)
from .env import BvnDualEnv, BvnVecEnv
from .replay import verify_replay
from .scoring import rescore_tournament_payload


def _strong_benchmark_spec() -> str | None:
    """Resolve the trained Strong RL benchmark directory when available."""
    cand = Path("submissions") / "strong_rl_benchmark"
    if (cand / "manifest.json").is_file() and (cand / "policy.onnx").is_file():
        if historical_submission_reason(cand) is None:
            try:
                verify_training_receipt(str(cand))
            except (OSError, ValueError):
                return None
            return str(cand)
    return None


def cmd_bench(args: argparse.Namespace) -> None:
    maps = resolve_map_pool(args.maps) if getattr(args, "maps", None) else None
    vec = BvnVecEnv(num_envs=args.num_envs, obs_delay_frames=args.delay, map_ids=maps)
    vec.reset_all(base_seed=42)
    rng = np.random.default_rng(42)
    a1 = rng.integers(0, NUM_ACTIONS, size=args.num_envs, dtype=np.uint8)
    a2 = rng.integers(0, NUM_ACTIONS, size=args.num_envs, dtype=np.uint8)

    for _ in range(10):
        vec.step_batch(a1, a2)

    t0 = time.perf_counter()
    for _ in range(args.steps):
        vec.step_batch(a1, a2)
    dt = time.perf_counter() - t0
    total_env_frames = args.num_envs * args.steps
    print(
        f"Benchmarked {args.num_envs} parallel envs x {args.steps} steps "
        f"(maps={sorted(set(vec.map_ids))}) = {total_env_frames:,} env-frames in {dt:.3f}s -> "
        f"{total_env_frames / dt:,.0f} FPS"
    )


def cmd_match(args: argparse.Namespace) -> None:
    try:
        rec = play_match(
            args.p1,
            args.p2,
            p1_fighter=args.f1,
            p2_fighter=args.f2,
            seed=args.seed,
            obs_delay_frames=args.delay,
            timeout_ms=args.timeout_ms,
            isolated=not args.in_process,
            required_track=args.track,
            replay_output_path=args.replay,
            map_id=args.map,
            replay_mode=args.replay_mode,
        )
    except ValueError as exc:
        raise SystemExit(f"MATCH ABORTED: {exc}")
    winner_str = (
        ("DRAW" if rec.finish_reason == "double_ko" else "UNRESOLVED")
        if rec.winner == 0
        else (f"P1 ({rec.p1_bot})" if rec.winner == 1 else f"P2 ({rec.p2_bot})")
    )
    print(
        f"Match [{rec.map_id}]: P1 {rec.p1_bot}[{rec.p1_fighter}] vs P2 {rec.p2_bot}[{rec.p2_fighter}] | "
        f"Winner: {winner_str} ({rec.finish_reason}) in {rec.total_frames} frames ({rec.total_frames/60:.1f}s)"
    )
    print(
        f"  P1 HP={rec.p1_hp:.0f} ({rec.p1_hp_rem_pct:.1f}%) DMG={rec.p1_damage_dealt:.0f} "
        f"MaxCombo={rec.p1_max_combo} Avg/P99={rec.p1_avg_ms:.3f}/{rec.p1_p99_ms:.3f}ms"
    )
    print(
        f"  P2 HP={rec.p2_hp:.0f} ({rec.p2_hp_rem_pct:.1f}%) DMG={rec.p2_damage_dealt:.0f} "
        f"MaxCombo={rec.p2_max_combo} Avg/P99={rec.p2_avg_ms:.3f}/{rec.p2_p99_ms:.3f}ms"
    )
    if rec.replay_path:
        print(f"  Replay saved to: {rec.replay_path}")


def cmd_tournament(args: argparse.Namespace) -> None:
    try:
        runner = TournamentRunner(
            bots=args.bots,
            fighters=tuple(args.fighters.split(",")) if args.fighters else ROSTER,
            seeds_per_pair=args.seeds,
            obs_delay_frames=args.delay,
            timeout_ms=args.timeout_ms,
            track=args.track,
            isolated=not args.in_process,
            output_dir=args.out,
            maps=args.maps,
            workers=args.workers,
            replay_mode=args.replay_mode,
            resume=args.resume,
            merge_from=args.merge,
            anchor=args.anchor,
            bootstrap=args.bootstrap,
        )
        res = runner.run()
    except ValueError as exc:
        raise SystemExit(f"TOURNAMENT ABORTED: {exc}")
    print(TournamentRunner.format_markdown(res["leaderboard"], res.get("h2h_matrix")))
    if args.out:
        print(f"Results & replays ({args.replay_mode}) written to: {Path(args.out).resolve()}")


def cmd_rescore(args: argparse.Namespace) -> None:
    target = Path(args.path)
    lb_file = (target / "leaderboard.json") if target.is_dir() else target
    if not lb_file.is_file():
        raise SystemExit(f"RESCORE FAILED: missing {lb_file}")
    raw = json.loads(lb_file.read_text(encoding="utf-8"))
    rescored = rescore_tournament_payload(
        raw,
        include_bots=args.only,
        exclude_bots=args.exclude,
        anchor=args.anchor,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(rescored, indent=2, ensure_ascii=False))
        return
    meta = rescored["filter_meta"]
    print(
        f"Rescored: {len(meta['included_bots'])}/{len(meta['all_bots'])} bots "
        f"(excluded={meta['excluded_bots'] or 'none'}, anchor={meta['anchor'] or 'mean=1500'}, "
        f"bootstrap={rescored['bt_stats']['bootstrap_samples']})"
    )
    print(TournamentRunner.format_markdown(rescored["leaderboard"], rescored.get("h2h_matrix")))


def _series_scores(result, name):
    """Include undecided series in the denominator for model selection."""
    totals = {}
    for item in result["series"]:
        pair = (item["p1_bot"], item["p2_bot"])
        if name not in pair:
            continue
        side = pair.index(name)
        tally = totals.setdefault(pair[1 - side], [0, 0])
        tally[0] += item["winner"] == side + 1
        tally[1] += 1
    return {bot: round(100 * wins / games, 2) for bot, (wins, games) in totals.items()}


def cmd_challenge(args: argparse.Namespace) -> None:
    """One-command validation + 3-tier benchmark gauntlet (COM_VeryHard / COM_Hell / Strong_RL)."""
    # 1. Validate first
    val_ns = argparse.Namespace(bot=args.bot, track=args.track, timeout_ms=args.timeout_ms)
    cmd_validate(val_ns)

    # 2. Build 3-tier benchmark ladder (avoid duplicating the challenger itself)
    ladder: list[str] = []
    for spec in ("builtin:VERY_HARD", "builtin:HELL"):
        if args.bot != spec:
            ladder.append(spec)
    strong = _strong_benchmark_spec()
    if strong:
        same_as_strong = (
            not args.bot.startswith("builtin:")
            and Path(args.bot).exists()
            and Path(strong).resolve() == Path(args.bot).resolve()
        )
        if not same_as_strong:
            ladder.append(strong)
    if args.include_spam and args.bot != "builtin:L1_SPAM_ATTACK":
        ladder.append("builtin:L1_SPAM_ATTACK")

    bots = [args.bot] + ladder
    out_dir = Path(args.out) if args.out else None
    runner = TournamentRunner(
        bots=bots,
        fighters=tuple(args.fighters.split(",")) if args.fighters else ROSTER,
        seeds_per_pair=args.seeds,
        track="open",  # Built-in COM benchmarks are scripted; candidate was already validated above.
        isolated=not args.in_process,
        output_dir=out_dir,
        maps=args.maps,
        workers=args.workers,
        replay_mode=args.replay_mode,
        anchor="COM_VeryHard",
        bootstrap=args.bootstrap,
    )
    res = runner.run()
    print("\n" + TournamentRunner.format_markdown(res["leaderboard"], res.get("h2h_matrix")))

    # Print clear tier certification summary for the challenger
    challenger_name = res["entrants"][0]["name"]
    h2h = _series_scores(res, challenger_name)
    row = next(r for r in res["leaderboard"] if r["bot"] == challenger_name)
    raw_vh = h2h.get("COM_VeryHard")
    raw_hell = h2h.get("COM_Hell")
    has_vh = raw_vh is not None and float(raw_vh) >= 0.0
    has_hell = raw_hell is not None and float(raw_hell) >= 0.0
    wr_vh = float(raw_vh) if has_vh else -1.0
    wr_hell = float(raw_hell) if has_hell else -1.0
    strong_name = None
    if strong:
        strong_resolved = str(Path(strong).resolve())
        for ent in res["entrants"][1:]:
            if ent.get("spec") and not str(ent["spec"]).startswith("builtin:") and Path(ent["spec"]).exists():
                if Path(ent["spec"]).resolve() == Path(strong_resolved):
                    strong_name = ent["name"]
                    break
    raw_strong = h2h.get(strong_name) if strong_name else None
    has_strong = raw_strong is not None and float(raw_strong) >= 0.0
    wr_strong = float(raw_strong) if has_strong else -1.0

    if args.bot == "builtin:HELL":
        tier = "中级基准自身 (B / COM_Hell)"
    elif args.bot == "builtin:VERY_HARD":
        tier = "低级基准自身 (C / COM_VeryHard)"
    elif wr_strong >= 55.0:
        tier = "超越高级基准 (S+)"
    elif wr_hell >= 65.0 and (row.get("weakest_fighter_wr") or 0.0) >= 45.0:
        tier = "达到高级基准门槛 (A / Strong)"
    elif wr_hell >= 50.0:
        tier = "达到中级基准 (B / Hell-level)"
    elif wr_vh >= 50.0:
        tier = "达到低级基准 (C / VeryHard-level)"
    else:
        tier = "未达低级基准 (D)"

    vh_str = f"{wr_vh:.1f}%" if has_vh else "N/A (self)"
    hell_str = f"{wr_hell:.1f}%" if has_hell else "N/A (self)"
    strong_line = f"  vs {strong_name} (高级基准): {wr_strong:.1f}%\n" if strong_name and has_strong else ""

    if not strong:
        print("Strong_RL unavailable: no verified current benchmark. Testing scripted opponents only.")
    print(
        f"=== CHALLENGE VERDICT: {challenger_name} ===\n"
        f"  Tier: {tier}\n"
        f"  Anchored Rating (COM_VeryHard = 0): {row['bt_elo']:+.1f} "
        f"(95% CI: [{row.get('bt_ci_low')}, {row.get('bt_ci_high')}])\n"
        f"  vs COM_VeryHard (低级基准): {vh_str}\n"
        f"  vs COM_Hell     (中级基准): {hell_str}\n"
        + strong_line
        + f"  Unresolved BO3: {row['unresolved_series']} | Weakest Fighter: {row['weakest_fighter_wr']}%"
    )


def cmd_eval_snapshots(args: argparse.Namespace) -> None:
    """Evaluate a folder of training snapshots against COM_VeryHard & COM_Hell to build an evolution curve."""
    snap_root = Path(args.snapshots_dir)
    if not snap_root.is_dir():
        raise SystemExit(f"EVAL-SNAPSHOTS FAILED: directory not found: {snap_root}")
    snaps = sorted(
        [p for p in snap_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file()],
        key=lambda p: p.name,
    )
    if not snaps:
        raise SystemExit(f"EVAL-SNAPSHOTS FAILED: no snapshot directories with manifest.json in {snap_root}")

    curve: list[dict] = []
    for snap in snaps:
        meta: dict = {}
        meta_file = snap / "snapshot_meta.json"
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        runner = TournamentRunner(
            bots=[str(snap), "builtin:VERY_HARD", "builtin:HELL"],
            fighters=tuple(args.fighters.split(",")) if args.fighters else ROSTER,
            seeds_per_pair=args.seeds,
            track="open",
            isolated=not args.in_process,
            maps=args.maps,
            workers=args.workers,
            replay_mode="none",
            anchor="COM_VeryHard",
            bootstrap=200,
        )
        res = runner.run()
        cname = res["entrants"][0]["name"]
        row = next(r for r in res["leaderboard"] if r["bot"] == cname)
        h2h = _series_scores(res, cname)
        point = {
            "snapshot": snap.name,
            "env_steps": meta.get("env_steps"),
            "wall_sec": meta.get("wall_sec"),
            "anchored_elo": row["bt_elo"],
            "ci_low": row.get("bt_ci_low"),
            "ci_high": row.get("bt_ci_high"),
            "wr_vs_very_hard": h2h.get("COM_VeryHard"),
            "wr_vs_hell": h2h.get("COM_Hell"),
            "weakest_fighter_wr": row.get("weakest_fighter_wr"),
            "unresolved_series": row.get("unresolved_series", 0),
        }
        curve.append(point)
        print(
            f"  {snap.name:20s} | steps={str(point['env_steps']):>10s} | "
            f"rating={point['anchored_elo']:+6.1f} | vs VH={point['wr_vs_very_hard']}% | "
            f"vs HELL={point['wr_vs_hell']}% | unres={point['unresolved_series']}"
        )

    out_path = Path(args.out) if args.out else (snap_root / "evolution_curve.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"maps": list(resolve_map_pool(args.maps)), "curve": curve}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Evolution curve written to: {out_path.resolve()}")


def cmd_validate(args: argparse.Namespace) -> None:
    """Strictly validate a submitted bot inside an isolated subprocess referee."""
    receipt_info = ""
    if args.track == "pure_rl":
        try:
            rec = verify_training_receipt(
                args.bot,
                expected_obs_delay=DEFAULT_OBS_DELAY_FRAMES,
            )
            receipt_info = (
                f" receipt=OK(steps={rec['total_env_steps']:,}, "
                f"wall={rec['wall_seconds']:.1f}s, sha={rec['model_sha256'][:8]})"
            )
        except ValueError as exc:
            raise SystemExit(f"VALIDATION FAILED (receipt): {exc}")

    public_maps = resolve_map_pool("public")
    with SubprocessBotRunner(
        args.bot,
        required_track=args.track,
        timeout_ms=args.timeout_ms,
        max_timeouts=1,
        max_illegal_actions=1,
    ) as runner:
        if runner.load_error is not None:
            raise SystemExit(f"VALIDATION FAILED (load): {runner.load_error}")

        for idx, fighter_id in enumerate(ROSTER):
            opp_id = ROSTER[(idx + 1) % len(ROSTER)]
            for map_index, mid in enumerate(public_maps):
                for side in (0, 1):
                    p1_f, p2_f = (fighter_id, opp_id) if side == 0 else (opp_id, fighter_id)
                    env = BvnDualEnv(p1_f, p2_f, obs_delay_frames=DEFAULT_OBS_DELAY_FRAMES, map_id=mid)
                    seed = 100 + idx * 10 + side + 2 * map_index
                    o1, o2 = env.reset(seed=seed)
                    runner.reset(fighter_id, opp_id, side=side, seed=seed)
                    if runner.disqualified:
                        raise SystemExit(
                            f"VALIDATION FAILED on {fighter_id} side={side} map={mid}: {runner.disqualify_reason}"
                        )
                    for step in range(90):
                        m1, m2 = env.action_masks()
                        obs = o1 if side == 0 else o2
                        mask = m1 if side == 0 else m2
                        a = runner.act(obs, mask)
                        if runner.disqualified:
                            raise SystemExit(
                                f"VALIDATION FAILED on {fighter_id} side={side} map={mid} step={step}: "
                                f"{runner.disqualify_reason}"
                            )
                        a1, a2 = (a, step % NUM_ACTIONS) if side == 0 else (step % NUM_ACTIONS, a)
                        o1, o2, _, _, done, _ = env.step(a1, a2)
                        if done:
                            break

        print(
            f"VALIDATION PASSED: {runner.name} (track={runner.track}, required={args.track}, "
            f"isolated=True{receipt_info}) | tested=4 fighters x 2 sides across {list(public_maps)} "
            f"({runner.latency.calls} steps) | avg={runner.latency.avg_ms:.3f}ms "
            f"p99={runner.latency.p99_ms:.3f}ms max={runner.latency.max_ms:.3f}ms "
            f"timeouts={runner.latency.timeouts} illegal={runner.latency.illegal_actions}"
        )


def cmd_verify_replay(args: argparse.Namespace) -> None:
    try:
        print(json.dumps(verify_replay(args.path)))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"REPLAY VERIFICATION FAILED: {exc}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    from .dashboard_server import run_server

    run_server(host=args.host, port=args.port, open_browser=not args.no_open)


def main() -> None:
    parser = argparse.ArgumentParser(prog="bvn-arena", description="BVN AI Arena CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench", help="Benchmark Rust VecEnv simulation FPS")
    p_bench.add_argument("--num-envs", type=int, default=64)
    p_bench.add_argument("--steps", type=int, default=2000)
    p_bench.add_argument("--delay", type=int, default=DEFAULT_OBS_DELAY_FRAMES)
    p_bench.add_argument("--maps", type=str, default="public", help="Map pool: public, hidden, all, or comma IDs")
    p_bench.set_defaults(func=cmd_bench)

    p_match = sub.add_parser("match", help="Run a single 1v1 match and optionally export replay")
    p_match.add_argument("--p1", required=True, help="Bot spec (e.g. builtin:HELL or path/to/bot)")
    p_match.add_argument("--p2", required=True, help="Bot spec")
    p_match.add_argument("--f1", default="ichigo", choices=ROSTER)
    p_match.add_argument("--f2", default="naruto", choices=ROSTER)
    p_match.add_argument("--map", default="seireitei", help="Map ID (public: shumatsu_no_tani, seireitei)")
    p_match.add_argument("--seed", type=int, default=1)
    p_match.add_argument("--delay", type=int, default=DEFAULT_OBS_DELAY_FRAMES)
    p_match.add_argument("--timeout-ms", type=float, choices=[DECISION_TIMEOUT_MS], default=DECISION_TIMEOUT_MS)
    p_match.add_argument("--track", choices=("open", "pure_rl"), default="open")
    p_match.add_argument("--in-process", action="store_true", help="Disable subprocess isolation (dev only)")
    p_match.add_argument("--replay", type=str, default=None)
    p_match.add_argument("--replay-mode", choices=("full", "compact"), default="full")
    p_match.set_defaults(func=cmd_match)

    p_tourn = sub.add_parser("tournament", help="Run a fair full-matrix round-robin tournament")
    p_tourn.add_argument("--bots", nargs="+", required=True, help="List of bot specs")
    p_tourn.add_argument("--fighters", type=str, default="ichigo,naruto,sasuke,uryuu")
    p_tourn.add_argument("--maps", type=str, default="public", help="Map pool: public, hidden, all, or comma IDs")
    p_tourn.add_argument("--seeds", type=int, default=1, help="Seeds per pair per map (16x2=32 BO3 series/seed/map)")
    p_tourn.add_argument("--workers", type=int, default=1, help="Parallel worker processes (recommend <= physical cores / 2)")
    p_tourn.add_argument("--replay-mode", choices=("full", "compact", "none"), default="compact")
    p_tourn.add_argument("--resume", action="store_true", help="Resume an interrupted tournament in --out")
    p_tourn.add_argument("--merge", type=str, default=None, help="Existing tournament dir to merge incrementally")
    p_tourn.add_argument("--anchor", type=str, default=None, help="Fixed 0-point anchor bot name (e.g. COM_VeryHard)")
    p_tourn.add_argument("--bootstrap", type=int, default=400, help="Bootstrap resamples for 95%% CI")
    p_tourn.add_argument("--delay", type=int, choices=[DEFAULT_OBS_DELAY_FRAMES], default=DEFAULT_OBS_DELAY_FRAMES)
    p_tourn.add_argument("--timeout-ms", type=float, choices=[DECISION_TIMEOUT_MS], default=DECISION_TIMEOUT_MS)
    p_tourn.add_argument("--track", choices=("open", "pure_rl"), default="open")
    p_tourn.add_argument("--in-process", action="store_true", help="Disable subprocess isolation (dev only)")
    p_tourn.add_argument("--out", type=str, default="results/tournament")
    p_tourn.set_defaults(func=cmd_tournament)

    p_rescore = sub.add_parser("rescore", help="Filter bots and recompute BT-Elo + 95%% CI offline")
    p_rescore.add_argument("path", help="Tournament directory or leaderboard.json path")
    p_rescore.add_argument("--exclude", nargs="*", default=None, help="Bot names to exclude before rescoring")
    p_rescore.add_argument("--only", nargs="*", default=None, help="Only keep these bot names")
    p_rescore.add_argument("--anchor", type=str, default=None, help="Fixed 0-point anchor bot name")
    p_rescore.add_argument("--bootstrap", type=int, default=400)
    p_rescore.add_argument("--seed", type=int, default=0)
    p_rescore.add_argument("--json", action="store_true", help="Print full rescored JSON")
    p_rescore.set_defaults(func=cmd_rescore)

    p_chal = sub.add_parser("challenge", help="Validate & run one-command 3-tier benchmark gauntlet")
    p_chal.add_argument("bot", help="Challenger bot spec or submission directory")
    p_chal.add_argument("--track", choices=("open", "pure_rl"), default="open")
    p_chal.add_argument("--maps", type=str, default="public", help="Map pool: public, hidden, all, or comma IDs")
    p_chal.add_argument("--fighters", type=str, default="ichigo,naruto,sasuke,uryuu")
    p_chal.add_argument("--seeds", type=int, default=1)
    p_chal.add_argument("--workers", type=int, default=2)
    p_chal.add_argument("--include-spam", action="store_true", help="Also test anti-meaty check vs L1_SpamAttack")
    p_chal.add_argument("--replay-mode", choices=("full", "compact", "none"), default="compact")
    p_chal.add_argument("--bootstrap", type=int, default=400)
    p_chal.add_argument("--timeout-ms", type=float, choices=[DECISION_TIMEOUT_MS], default=DECISION_TIMEOUT_MS)
    p_chal.add_argument("--in-process", action="store_true")
    p_chal.add_argument("--out", type=str, default=None)
    p_chal.set_defaults(func=cmd_challenge)

    p_snap = sub.add_parser("eval-snapshots", help="Evaluate training snapshot folders into an evolution curve")
    p_snap.add_argument("snapshots_dir", help="Directory containing timestamped/step snapshot folders")
    p_snap.add_argument("--maps", type=str, default="public")
    p_snap.add_argument("--fighters", type=str, default="ichigo,naruto,sasuke,uryuu")
    p_snap.add_argument("--seeds", type=int, default=1)
    p_snap.add_argument("--workers", type=int, default=2)
    p_snap.add_argument("--in-process", action="store_true")
    p_snap.add_argument("--out", type=str, default=None)
    p_snap.set_defaults(func=cmd_eval_snapshots)

    p_val = sub.add_parser("validate", help="Strictly validate a submitted bot in an isolated process")
    p_val.add_argument("bot", help="Bot spec or submission path")
    p_val.add_argument("--track", choices=("open", "pure_rl"), default="open")
    p_val.add_argument("--timeout-ms", type=float, choices=[DECISION_TIMEOUT_MS], default=DECISION_TIMEOUT_MS)
    p_val.set_defaults(func=cmd_validate)

    p_replay = sub.add_parser("verify-replay", help="Replay the original input stream with the pinned native kernel")
    p_replay.add_argument("path")
    p_replay.set_defaults(func=cmd_verify_replay)

    p_dash = sub.add_parser("dashboard", help="Start the local Esports Hub & Replay Center")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.add_argument("--no-open", action="store_true")
    p_dash.set_defaults(func=cmd_dashboard)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
