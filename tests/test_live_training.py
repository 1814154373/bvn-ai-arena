import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("strong", Path(__file__).resolve().parents[1]/"starter_kit/train_strong_benchmark.py")
strong = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strong)


@pytest.mark.parametrize("cuts", [[], [(0, 0), (2, 3), (0, 4), (1, 6)]])
def test_segmented_gru_matches_stepwise_outputs_and_gradients(cuts):
    torch.manual_seed(71)
    model = strong.GruActorCritic(hidden=16)
    obs = torch.randn(3, 7, strong.OBS_DIM, requires_grad=True)
    done = torch.zeros(3, 7)
    for row, t in cuts:
        done[row, t] = 1
    h = torch.randn(1, 3, 16)
    logits, values = model.forward_sequence(obs, done, h)
    refs, vals = [], []
    for i in range(7):
        x, v, h = model(obs[:, i], h)
        refs.append(x)
        vals.append(v)
        h = h.masked_fill(done[:, i].bool()[None, :, None], 0.)
    ref, val = torch.stack(refs, 1), torch.stack(vals, 1)
    torch.testing.assert_close(logits, ref)
    torch.testing.assert_close(values, val)
    grad = torch.autograd.grad(logits.sum()+values.sum(), obs)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(ref.sum()+val.sum(), obs)[0])


@pytest.mark.parametrize("bad", ['{}','{"reason":"x","stop":1}','{"reason":"x","selfplay":2}',
                                 '{"reason":"x","shape":NaN}', '{"reason":"x","extra":1}'])
def test_invalid_plan(bad):
    with pytest.raises(ValueError):
        strong.read_plan(bad)


def test_selfplay_and_weights():
    rng = np.random.default_rng(77)
    for _ in range(30):
        assert strong.sample_opponent(1, rng, [7], {}, selfplay=1) == ("snap", 7)
        assert strong.sample_opponent(3, rng, [7], {}, selfplay=0)[0] == "builtin"
    pairs = strong.build_matchups(96, [1, 3, 1, 1])
    assert len(set(pairs)) == 16 and sum(a == "naruto" for a,b in pairs) == 48


@pytest.mark.parametrize("invalid", ['{"21":1}', '{"0":true}', '{"1":NaN}', '[]'])
def test_exploration_validation(invalid):
    with pytest.raises(ValueError):
        strong.read_plan('{"reason":"trial","explore":'+invalid+'}')
    assert strong.read_plan('{"reason":"trial","explore":{"0":-2}}')["explore"]["0"] == -2
