"""The optional PPO job clock is independent from setup; there is no tournament training limit."""
from types import SimpleNamespace

import pytest

from bvn_arena import BudgetedVecEnv, TrainingBudgetExhausted


def test_cold_setup_is_not_active_training_and_clock_cannot_be_restarted(monkeypatch):
    from bvn_arena import budget
    now = 10.0
    monkeypatch.setattr(budget, "time", SimpleNamespace(perf_counter=lambda: now))
    e = BudgetedVecEnv(num_envs=1, max_wall_sec=3.0, defer_wall_clock=True)
    e.reset_all()
    now += 30.0  # slower than this job's entire requested training window
    assert e.wall_seconds == 0 and not e.budget_exhausted
    e.begin_training()
    now += 0.75
    e.begin_training()
    e.step_batch([0], [0])
    assert e.wall_seconds == 0.75 and e.total_env_steps == 1
    now += 2.25
    assert e.budget_exhausted
    with pytest.raises(TrainingBudgetExhausted):
        e.step_batch([0], [0])
    assert e.freeze_clock() == 3.0
    with pytest.raises(TrainingBudgetExhausted):
        e.begin_training()


def test_first_step_starts_a_deferred_clock_and_freeze_without_sampling_is_terminal(monkeypatch):
    from bvn_arena import budget
    now = 5.0
    monkeypatch.setattr(budget, "time", SimpleNamespace(perf_counter=lambda: now))
    e = BudgetedVecEnv(num_envs=1, max_wall_sec=1.0, defer_wall_clock=True)
    now += 50
    e.step_batch([0], [0])
    now += 1
    assert e.wall_seconds == 1.0 and e.budget_exhausted
    empty = BudgetedVecEnv(num_envs=1, defer_wall_clock=True)
    now += 50
    assert empty.freeze_clock() == 0.0 and empty.total_env_steps == 0
    with pytest.raises(TrainingBudgetExhausted):
        empty.step_batch([0], [0])
