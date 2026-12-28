"""Training opponents only. No entrant inference code imports this file."""
import numpy as np
from bvn_arena import ROSTER, DEFAULT_OBS_DELAY_FRAMES

# (opponent, run-length encoded [action, frames] input loop)
TAPES = {
    "barrage": ("uryuu", [[10, 1], [0, 35]]),
    "guard": ("ichigo", [[2, 24], [5, 40], [7, 8], [8, 8]]),
    "pressure": ("naruto", [[2, 26], [7, 12], [9, 8], [2, 20], [8, 10]]),
    "meter": ("sasuke", [[2, 16], [14, 6], [10, 8], [7, 10]]),
}


def compile_drills(items):
    if not isinstance(items, list) or len(items) > 32:
        raise ValueError("drills must be a list of up to 32 entries")
    pools = {f: [] for f in ROSTER}
    names = set()
    for d in items:
        if not isinstance(d, dict) or d.keys() - {"name", "weight", "fighter", "loop", "jitter"}:
            raise ValueError("bad drill")
        name, weight = d.get("name"), d.get("weight")
        if not isinstance(name, str) or not name.isidentifier() or len(name)>40 or name in names:
            raise ValueError("use unique drill names")
        names.add(name)
        fighter, loop = TAPES.get(name, (None, None))
        fighter, loop = d.get("fighter", fighter), d.get("loop", loop)
        jitter = d.get("jitter", 0)
        if fighter not in ROSTER or type(weight) not in (float, int) or not 0 < weight <= 1:
            raise ValueError("invalid drill fighter or weight")
        if type(jitter) != int or not 0 <= jitter <= 300:
            raise ValueError("jitter outside 0..300")
        if not isinstance(loop, list) or not 1 <= len(loop) <= 128:
            raise ValueError("missing or oversized drill loop")
        tape = []
        for pair in loop:
            if (not isinstance(pair, list) or len(pair)!=2 or any(type(x)!=int for x in pair)
                    or not 0 <= pair[0] <= 20 or not 1 <= pair[1] <= 600):
                raise ValueError("expected [action, frames]")
            tape.extend([pair[0]] * pair[1])
        pools[fighter].append((weight, "drill:"+name, tape, jitter))
        if sum(d[0] for d in pools[fighter]) > 1+1e-9:
            raise ValueError("total drill probability per opponent exceeds 1")
    return pools


class Signals:
    """Optional event rewards from policy observations only. No action recommendations."""
    def __init__(self, n):
        self.peak = np.zeros(n)
        self.quiet = np.zeros(n, dtype=int)
        self.cool = np.zeros(n, dtype=int)
        self.counts = dict(block=0, avoid=0, reserve=0., spent=0.)

    def step(self, before, after, received, done, plan):
        valid = ~done  # auto-reset replaces terminal observations
        block = valid & (np.rint(after[:,18]*14)==7) & (np.rint(before[:,18]*14)!=7)
        gain = np.maximum(0., after[:,12]-self.peak) * valid
        spent = np.maximum(0., before[:,12]-after[:,12]) * valid
        self.peak = np.where(valid, np.maximum(after[:,12], self.peak), 0.)
        self.quiet = np.where(valid & (received==0) & ~block, self.quiet+1, 0)
        # Approximation only. The observation has no projectile IDs. Require a
        # continuous incoming slot, a sign crossing and a damage-free interval.
        def passing(i):
            p,q = before[:,i:i+6], after[:,i:i+6]
            return ((p[:,1]>0) & (q[:,1]>0) & (p[:,4]==q[:,4]) &
                    (p[:,2]*p[:,4]<0) & (q[:,2]*q[:,4]>=0) &
                    (np.abs(q[:,2]-p[:,2])<.1))
        avoid = ((self.quiet>DEFAULT_OBS_DELAY_FRAMES) & (self.cool<=0)
                 & passing(60))
        self.cool = np.where(done, 0, np.where(avoid, 20, self.cool-1))
        self.counts["block"] += int(block.sum())
        self.counts["avoid"] += int(avoid.sum())
        self.counts["reserve"] += float(gain.sum())
        self.counts["spent"] += float(spent.sum())
        return (plan.get("block",0.) * block + plan.get("avoid",0.) * avoid
                + plan.get("reserve",0.) * gain)
