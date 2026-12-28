"""Fast in-process BO3 evaluator for comparing candidate ONNX policies (decision modes).

This is a development helper; official numbers come from `bvn-arena tournament`.
It mirrors the sports_v5 BO3 structure: 32 mirrored series per map and seed, side
swap between games, per-game bot resets, and the 3600-frame no-damage watchdog.

Example:
  python starter_kit/eval_candidate.py --bot results/decision_eval/det \
      --opponents builtin:HELL builtin:L3 builtin:VERY_HARD builtin:L1_SPAM_ATTACK \
      --seeds 1 2 --out results/decision_eval/det_bo3.json
"""
from __future__ import annotations

import argparse
from itertools import product
import json
import time
from pathlib import Path


from bvn_arena import (
    DEFAULT_OBS_DELAY_FRAMES,
    ROSTER,
    BvnDualEnv,
    SandboxedBotWrapper,
    load_bot_from_spec,
)

from bvn_arena.constants import RULES, PUBLIC_MAPS

STALL_FRAMES = RULES["stall_watchdog_frames"]


def play_game(our_bot, opp_bot, our_fighter: str, opp_fighter: str, our_side: int, seed: int, carry=(None, None), map_id=None):
    if our_side == 0:
        p1f, p2f = our_fighter, opp_fighter
    else:
        p1f, p2f = opp_fighter, our_fighter
    env = BvnDualEnv(p1_fighter=p1f, p2_fighter=p2f, obs_delay_frames=DEFAULT_OBS_DELAY_FRAMES,
                     mirror_p2=True, record_replay=False, seed=seed, map_id=map_id)
    o1, o2 = env.reset(seed, carry[our_side], carry[1 - our_side])
    our_bot.reset_match_stats()
    opp_bot.reset_match_stats()
    our_bot.reset(our_fighter, opp_fighter, side=our_side, seed=seed)
    opp_bot.reset(opp_fighter, our_fighter, side=1 - our_side, seed=seed)
    frames = 0
    frames_since_damage = 0
    dmg_for = dmg_against = 0.0
    while True:
        m1, m2 = env.action_masks()
        if our_side == 0:
            a = int(our_bot.act(o1, m1))
            b = int(opp_bot.act(o2, m2))
            a1, a2 = a, b
        else:
            b = int(opp_bot.act(o1, m1))
            a = int(our_bot.act(o2, m2))
            a1, a2 = b, a
        for bot in (our_bot, opp_bot):
            if bot.disqualified:
                raise ValueError(f"{bot.name}: {bot.disqualify_reason}")
        o1, o2, _, _, done, info = env.step(a1, a2)
        frames += 1
        d1 = float(info["damage_dealt_p1"])
        d2 = float(info["damage_dealt_p2"])
        if our_side == 0:
            dmg_for += d1
            dmg_against += d2
        else:
            dmg_for += d2
            dmg_against += d1
        if d1 or d2:
            frames_since_damage = 0
        else:
            frames_since_damage += 1
        if done:
            stats = env.stats()
            meters = (stats["p1_qi"], stats["p2_qi"])
            carry = (meters[our_side], meters[1 - our_side])
            w = int(info["winner"])
            if w == 0:
                return 0, frames, dmg_for, dmg_against, carry  # double KO draw
            our_won = (w == 1) if our_side == 0 else (w == 2)
            return (1 if our_won else 2), frames, dmg_for, dmg_against, carry
        if frames_since_damage >= STALL_FRAMES:
            return -1, frames, dmg_for, dmg_against, carry  # unresolved


def eval_bo3(bot_spec: str, opponents: list[str], seeds: list[int]) -> dict:
    t0 = time.perf_counter()
    report: dict = {"bot": bot_spec, "seeds": seeds, "maps": list(PUBLIC_MAPS), "opponents": {}}
    for opp_spec in opponents:
        our_bot = SandboxedBotWrapper(load_bot_from_spec(bot_spec), timeout_ms=float("inf"))
        opp_bot = SandboxedBotWrapper(load_bot_from_spec(opp_spec), timeout_ms=float("inf"))
        per_f = {f: {"games": 0, "wins": 0, "losses": 0, "draws": 0, "unresolved": 0,
                     "series": 0, "series_wins": 0, "frames": 0.0} for f in ROSTER}
        series_rows = []
        sw = sl = su = 0
        gw = gl = gd = gu = 0
        frames_sum = 0.0
        dmg_for_sum = dmg_against_sum = 0.0
        for seed, map_index, first_side in product(seeds, range(len(PUBLIC_MAPS)), (0, 1)):
            for pi, f1 in enumerate(ROSTER):
                for pj, f2 in enumerate(ROSTER):
                    lo, hi = sorted((pi, pj))
                    pair_seed = seed * 100000 + map_index * 10000 + lo * 1000 + hi * 100
                    game_seed = pair_seed
                    our_wins = opp_wins = 0
                    carry = (None, None)
                    events = []
                    for g in range(3):
                        side = (first_side + g) % 2
                        game_seed += 1
                        res, frames, df, da, carry = play_game(our_bot, opp_bot, f1, f2, side, game_seed, carry, PUBLIC_MAPS[map_index])
                        events.append(dict(side=side, result=res, frames=frames, dealt=float(df), received=float(da)))
                        frames_sum += frames
                        dmg_for_sum += df
                        dmg_against_sum += da
                        pf = per_f[f1]
                        pf["games"] += 1
                        pf["frames"] += frames
                        if res == 1:
                            our_wins += 1
                            gw += 1
                            pf["wins"] += 1
                        elif res == 2:
                            opp_wins += 1
                            gl += 1
                            pf["losses"] += 1
                        elif res == 0:
                            gd += 1
                            pf["draws"] += 1
                        else:
                            gu += 1
                            pf["unresolved"] += 1
                            break  # technical abort ends the series
                        if our_wins >= 2 or opp_wins >= 2 or g == 2:
                            break
                    series_rows.append(dict(seed=seed, map=PUBLIC_MAPS[map_index], first_side=first_side,
                                            us=f1, them=f2, games=events,
                                            outcome="win" if our_wins >= 2 else "loss" if opp_wins >= 2 else "unresolved"))
                    per_f[f1]["series"] += 1
                    if our_wins >= 2:
                        sw += 1
                        per_f[f1]["series_wins"] += 1
                    elif opp_wins >= 2:
                        sl += 1
                    else:
                        su += 1
        total_games = gw + gl + gd + gu
        total_series = sw + sl + su
        report["opponents"][opp_spec] = {
            "series_rows": series_rows,
            "series": total_series, "series_wins": sw, "series_losses": sl,
            "series_unresolved": su,
            "series_win_rate": round(sw / max(1, total_series) * 100.0, 2),
            "games": total_games, "game_wins": gw, "game_losses": gl, "game_draws": gd, "game_unresolved": gu,
            "game_win_rate": round(gw / max(1, total_games) * 100.0, 2),
            "avg_frames": round(frames_sum / max(1, total_games), 1),
            "avg_dmg_for": round(dmg_for_sum / max(1, total_games), 1),
            "avg_dmg_against": round(dmg_against_sum / max(1, total_games), 1),
            "per_fighter": {
                f: {**v,
                    "game_wr": round(v["wins"] / max(1, v["games"]) * 100.0, 1),
                    "series_wr": round(v["series_wins"] / max(1, v["series"]) * 100.0, 1)}
                for f, v in per_f.items()
            },
        }
        print(f"{opp_spec}: series {sw}-{sl}-{su} (WR {report['opponents'][opp_spec]['series_win_rate']:.1f}%) "
              f"games W-L-D-U {gw}-{gl}-{gd}-{gu} avg_frames {report['opponents'][opp_spec]['avg_frames']:.0f} | "
              + " ".join(f"{f}={report['opponents'][opp_spec]['per_fighter'][f]['game_wr']:.0f}%" for f in ROSTER),
              flush=True)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bot", required=True)
    p.add_argument("--opponents", nargs="+",
                   default=["builtin:HELL", "builtin:L3", "builtin:VERY_HARD", "builtin:L1_SPAM_ATTACK"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    rep = eval_bo3(args.bot, args.opponents, args.seeds)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"done in {rep['elapsed_sec']}s")


if __name__ == "__main__":
    main()
