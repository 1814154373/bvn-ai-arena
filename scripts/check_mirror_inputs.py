"""Stress mirrored legal inputs on the reference stage and both public arenas."""
import random

import numpy as np

from bvn_arena import Action, BvnDualEnv, ROSTER
from bvn_arena.constants import DEFAULT_MAP_ID, PUBLIC_MAPS


def main():
    for mid in (DEFAULT_MAP_ID, *PUBLIC_MAPS):
        seen = set()
        count = 0
        for fighter in ROSTER:
            for seed in range(48):
                rng = random.Random(seed)
                env = BvnDualEnv(fighter, fighter, obs_delay_frames=15, mirror_p2=True,
                                 seed=seed, map_id=mid)
                # Exercise expensive simultaneous moves immediately. This is a
                # synthetic stress fixture, not a tournament opening condition.
                left, right = env.reset(seed, 300, 300)
                for frame in range(900):
                    mask, other = env.action_masks()
                    if (not np.array_equal(mask, other)
                            or not np.allclose(left, right, atol=1e-3, rtol=0)):
                        raise AssertionError((mid, fighter, seed, frame, np.argmax(abs(left-right))))
                    choices = np.flatnonzero(mask).tolist()
                    if Action.MOVE_RIGHT in choices:
                        choices.extend([int(Action.MOVE_RIGHT)] * 10)
                    action = rng.choice(choices)
                    seen.add(action)
                    left, right, r1, r2, done, _ = env.step(action, action)
                    if abs(r1-r2) > 1e-5 or done and not np.allclose(left, right, atol=1e-3, rtol=0):
                        raise AssertionError((mid, fighter, seed, frame, r1, r2))
                    count += 1
                    if done:
                        break
        print(f"{mid}: {count} steps, {len(seen)} distinct actions", flush=True)


if __name__ == "__main__":
    main()
