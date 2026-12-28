"""Lightweight public vector benchmark. Run each Rayon setting in a fresh process."""
import os
import subprocess
import sys
import time


def profile(n, batches):
    import numpy as np
    from bvn_arena import BudgetedVecEnv
    env = BudgetedVecEnv(num_envs=n, max_env_steps=n*(batches+10))
    env.reset_all()
    actions = np.zeros(n, dtype=np.uint8)
    native = transfer = masks = 0.
    for i in range(batches+10):
        t = time.perf_counter()
        a = actions.tolist()
        start = time.perf_counter()
        x, y, *rest = env.vec._core.step_batch(a, a)
        end = time.perf_counter()
        np.asarray(x, np.float32)
        np.asarray(y, np.float32)
        for v in rest:
            np.asarray(v)
        converted = time.perf_counter()
        env.action_masks_all()
        if i >= 10:
            native += end-start
            transfer += start-t+converted-end
            masks += time.perf_counter()-converted
    print(os.getenv("RAYON_NUM_THREADS", "auto"), n, round(n*batches/(native+transfer+masks)),
          *(round(v*1e6/batches) for v in (native, transfer, masks)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("threads envs SPS Rust+PyO3_us lists+numpy_us masks_us", flush=True)
        for threads in ("1", "4", "8", "auto"):
            env = os.environ.copy()
            env.pop("RAYON_NUM_THREADS", None)
            if threads != "auto":
                env["RAYON_NUM_THREADS"] = threads
            subprocess.run([sys.executable, __file__, "batch"], env=env, check=True)
    else:
        for size in (96, 256):
            profile(size, 400)
