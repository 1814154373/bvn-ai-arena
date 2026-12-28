"""Offline stress tests using the unmodified submission controller."""
import argparse
import json
from pathlib import Path
from itertools import product

from bvn_arena import BvnDualEnv, ROSTER, load_bot_from_spec
from bvn_arena.constants import PUBLIC_MAPS
from drills import TAPES, compile_drills
try:
    from coverage_stats import measure
except ImportError:
    from bvn_arena.coverage_stats import measure


def play(bot, fighter, opponent, tape, side, seed, arena, qi, limit):
    pair = (fighter, opponent) if side==0 else (opponent, fighter)
    env = BvnDualEnv(*pair, seed=seed, map_id=arena, record_replay=True)
    obs = env.reset(seed, qi, qi)
    bot.reset(fighter, opponent, side=side, seed=seed)
    legal = [0]*21
    first_seen = first_damage = None
    for i in range(limit):
        mask = env.action_masks()[side]
        if first_seen is None and obs[side][61]>0:
            first_seen = i+1
        for k, enabled in enumerate(mask):
            legal[k] += int(enabled)
        act = int(bot.act(obs[side], mask))
        inputs = [tape[i%len(tape)]]*2
        inputs[side] = act
        o1,o2,_,_,done,info = env.step(*inputs)
        obs = o1,o2
        if first_damage is None and info[f"damage_dealt_p{2-side}"]>0:
            first_damage = i+1
        if done:
            break
    replay = json.loads(env.export_replay_json("left","right"))
    stats = replay["stats"]
    return dict(fighter=fighter, opponent=opponent, side=side, seed=seed, map=arena,
                qi=qi, winner=stats["winner"], received=stats[f"p{2-side}_damage_dealt"],
                dealt=stats[f"p{side+1}_damage_dealt"], first_seen=first_seen,
                first_damage=first_damage, legal=legal, **measure(replay["frames"],stats,side,replay["actions"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bot", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tests", nargs="+", choices=TAPES, default=list(TAPES))
    p.add_argument("--fighters", nargs="+", choices=ROSTER, default=ROSTER)
    p.add_argument("--maps", nargs="+", choices=PUBLIC_MAPS, default=PUBLIC_MAPS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--sides", nargs="+", type=int, choices=[0,1], default=[0,1])
    p.add_argument("--qi", nargs="+", type=int, default=[0])
    p.add_argument("--limit", type=int, default=900)
    args = p.parse_args()
    if not 1<=args.limit<=3600 or any(not 0<=q<=300 for q in args.qi):
        p.error("limit 1..3600, qi 0..300")
    bot = load_bot_from_spec(args.bot)
    rows = []
    for name in args.tests:
        opponent = TAPES[name][0]
        tape = compile_drills([dict(name=name,weight=1)])[opponent][0][2]
        start = len(rows)
        for params in product(args.fighters,args.sides,args.seeds,args.maps,args.qi):
            fighter,*rest = params
            rows.append(dict(test=name, **play(bot,fighter,opponent,tape,*rest,args.limit)))
        batch = rows[start:]
        print(name, len(batch), "wins", sum(r["winner"]==r["side"]+1 for r in batch),
              "blocks", sum(r["stats"]["blocks"] for r in batch),
              "net", round(sum(r["dealt"]-r["received"] for r in batch),1), flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
