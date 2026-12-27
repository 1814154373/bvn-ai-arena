from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .arena import TournamentRunner, play_match
from .bot_api import SubprocessBotRunner
from .budget import verify_training_receipt
from .constants import DECISION_TIMEOUT_MS, DEFAULT_OBS_DELAY_FRAMES, NUM_ACTIONS, ROSTER
from .env import BvnDualEnv, BvnVecEnv
from .replay import verify_replay


def cmd_bench(args: argparse.Namespace) -> None:
    vec = BvnVecEnv(num_envs=args.num_envs, obs_delay_frames=args.delay)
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
        f"= {total_env_frames:,} env-frames in {dt:.3f}s -> {total_env_frames / dt:,.0f} FPS"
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
        )
    except ValueError as exc:
        raise SystemExit(f"MATCH ABORTED: {exc}")
    winner_str = (
        ("DRAW" if rec.finish_reason == "double_ko" else "UNRESOLVED")
        if rec.winner == 0
        else (f"P1 ({rec.p1_bot})" if rec.winner == 1 else f"P2 ({rec.p2_bot})")
    )
    print(
        f"Match: P1 {rec.p1_bot}[{rec.p1_fighter}] vs P2 {rec.p2_bot}[{rec.p2_fighter}] | "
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
            isolated=True,
            output_dir=args.out,
        )
        res = runner.run()
    except ValueError as exc:
        raise SystemExit(f"TOURNAMENT ABORTED: {exc}")
    print(TournamentRunner.format_markdown(res["leaderboard"], res.get("h2h_matrix")))
    if args.out:
        print(f"Results & replays written to: {Path(args.out).resolve()}")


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
            for side in (0, 1):
                p1_f, p2_f = (fighter_id, opp_id) if side == 0 else (opp_id, fighter_id)
                env = BvnDualEnv(p1_f, p2_f, obs_delay_frames=DEFAULT_OBS_DELAY_FRAMES)
                seed = 100 + idx * 10 + side
                o1, o2 = env.reset(seed=seed)
                runner.reset(fighter_id, opp_id, side=side, seed=seed)
                if runner.disqualified:
                    raise SystemExit(
                        f"VALIDATION FAILED on {fighter_id} side={side}: {runner.disqualify_reason}"
                    )
                for step in range(90):
                    m1, m2 = env.action_masks()
                    obs = o1 if side == 0 else o2
                    mask = m1 if side == 0 else m2
                    a = runner.act(obs, mask)
                    if runner.disqualified:
                        raise SystemExit(
                            f"VALIDATION FAILED on {fighter_id} side={side} step={step}: "
                            f"{runner.disqualify_reason}"
                        )
                    a1, a2 = (a, step % NUM_ACTIONS) if side == 0 else (step % NUM_ACTIONS, a)
                    o1, o2, _, _, done, _ = env.step(a1, a2)
                    if done:
                        break

        print(
            f"VALIDATION PASSED: {runner.name} (track={runner.track}, required={args.track}, "
            f"isolated=True{receipt_info}) | tested=4 fighters x 2 sides ({runner.latency.calls} steps) | "
            f"avg={runner.latency.avg_ms:.3f}ms p99={runner.latency.p99_ms:.3f}ms "
            f"max={runner.latency.max_ms:.3f}ms timeouts={runner.latency.timeouts} "
            f"illegal={runner.latency.illegal_actions}"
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
    p_bench.set_defaults(func=cmd_bench)

    p_match = sub.add_parser("match", help="Run a single 1v1 match and optionally export replay")
    p_match.add_argument("--p1", required=True, help="Bot spec (e.g. builtin:L3 or path/to/bot)")
    p_match.add_argument("--p2", required=True, help="Bot spec")
    p_match.add_argument("--f1", default="ichigo", choices=ROSTER)
    p_match.add_argument("--f2", default="naruto", choices=ROSTER)
    p_match.add_argument("--seed", type=int, default=1)
    p_match.add_argument("--delay", type=int, default=DEFAULT_OBS_DELAY_FRAMES)
    p_match.add_argument("--timeout-ms", type=float, choices=[DECISION_TIMEOUT_MS], default=DECISION_TIMEOUT_MS)
    p_match.add_argument("--track", choices=("open", "pure_rl"), default="open")
    p_match.add_argument("--in-process", action="store_true", help="Disable subprocess isolation (dev only)")
    p_match.add_argument("--replay", type=str, default=None)
    p_match.set_defaults(func=cmd_match)

    p_tourn = sub.add_parser("tournament", help="Run a fair full-matrix round-robin tournament")
    p_tourn.add_argument("--bots", nargs="+", required=True, help="List of bot specs")
    p_tourn.add_argument("--fighters", type=str, default="ichigo,naruto,sasuke,uryuu")
    p_tourn.add_argument("--seeds", type=int, default=1, help="Seeds per matchup pair (16x2=32 BO3 series/seed)")
    p_tourn.add_argument("--delay", type=int, choices=[DEFAULT_OBS_DELAY_FRAMES], default=DEFAULT_OBS_DELAY_FRAMES)
    p_tourn.add_argument("--timeout-ms", type=float, choices=[DECISION_TIMEOUT_MS], default=DECISION_TIMEOUT_MS)
    p_tourn.add_argument("--track", choices=("open", "pure_rl"), default="open")
    p_tourn.add_argument("--out", type=str, default="results/tournament")
    p_tourn.set_defaults(func=cmd_tournament)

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
