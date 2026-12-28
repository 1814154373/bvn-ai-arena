import json

import numpy as np
import pytest

from bvn_arena import BvnDualEnv, _bvn_core
from bvn_arena.budget import compute_ruleset_fingerprint
from bvn_arena.coverage_stats import measure
from bvn_arena.replay import expand_replay, strip_replay_frames
from starter_kit.drills import compile_drills, Signals


@pytest.mark.parametrize("items", [
    [{"name":"barrage","weight":.9},{"name":"other","fighter":"uryuu","weight":.2,"loop":[[5,1]]}],
    [{"name":"guard","weight":float("nan")}],
    [{"name":"guard","weight":1,"loop":[[21,2]]}],
    [{"name":"guard","weight":1,"jitter":-1}],
    [{"name":"guard","weight":1,"loop":[[True,2]]}],
])
def test_invalid_curricula(items):
    with pytest.raises(ValueError):
        compile_drills(items)


def test_held_input_is_not_a_block():
    env = BvnDualEnv("uryuu","sasuke",record_replay=True,seed=42,map_id="shumatsu_no_tani")
    env.reset(42,0,0)
    tape = compile_drills([dict(name="barrage",weight=1)])["uryuu"][0][2]
    signals = Signals(1)
    obs = env.reset(42,0,0)[1][None]
    for i in range(80):
        _,after,_,_,done,info = env.step(tape[i%len(tape)],5)
        rew = signals.step(obs,after[None],np.array([info["damage_dealt_p1"]]),np.array([done]),{})
        assert not rew.any()
        obs = after[None]
    r = json.loads(env.export_replay_json("a","b"))
    r.update(num_actions=21,kernel_sha256=_bvn_core.KERNEL_SHA256, ruleset_fingerprint=compute_ruleset_fingerprint())
    mask = [[0]*21 for _ in range(2)]
    rebuilt = expand_replay(strip_replay_frames(r),legal_counts=mask)
    row = measure(rebuilt["frames"],r["stats"],1,r["actions"])
    assert row["inputs"][5] > row["stats"]["blocks"] == signals.counts["block"] == 2
    assert row["stats"]["shots"] == 2
    assert mask[1][5]>0 and mask[1][16]==0


def test_peak_credit_once_and_no_cross_episode_rewards():
    s = Signals(1)
    x = np.zeros((1,84))
    def step(qi,done=False):
        y = x.copy()
        y[:,12] = qi
        r = s.step(x,y,np.array([0]),np.array([done]),dict(reserve=1))
        x[:] = y
        return r[0]
    assert [step(.5),step(0),step(.5),step(1),step(0,True),step(.5)] == [.5,0,0,.5,0,.5]


def test_mirrored_right_side_inputs_and_probe_summary(tmp_path):
    from bvn_arena.seat_catalog import probe_summary
    env = BvnDualEnv(record_replay=True, mirror_p2=True)
    env.reset()
    env.step(0, 2)
    r = json.loads(env.export_replay_json("a","b"))
    row = measure(r["frames"], r["stats"], 1, r["actions"])
    assert row["inputs"] == {2:1}
    test = dict(test="pressure",fighter="naruto",qi=0,side=1,winner=2,dealt=42,received=10,**row)
    path = tmp_path/"probe.json"
    path.write_text(json.dumps([test,test]))
    result, = probe_summary(tmp_path)
    assert result["wins"] == 2 and result["net"] == 64
    path.write_text("[")
    assert probe_summary(tmp_path) == []


def test_delayed_crossing_is_not_credited_after_damage():
    s = Signals(2)
    x = np.zeros((2,84))
    x[:,61], x[:,62], x[:,64] = 1., .02, -.5
    for _ in range(18):
        s.step(x,x,np.array([0,1]),np.array([False,False]),{})
    y=x.copy()
    y[:,62] = -.01
    assert list(s.step(x,y,np.zeros(2),np.zeros(2,dtype=bool),dict(avoid=1))) == [1,0]
    assert not s.step(x,y,np.zeros(2),np.zeros(2,dtype=bool),dict(avoid=1)).any()
